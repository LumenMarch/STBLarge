"""Round 11 lands into independent poisoned slots before any GEMV or repeated timing."""
import ctypes as C
import random
import numpy as np


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def land(lib, host, kh, put, weights, scales, g, report):
    ptr, i, u = C.c_void_p, C.c_int, C.c_uint32
    lib.stbl_gemv_fp8b_cols_kc10.argtypes = lib.stbl_gemv_fp8b_cols_p7c.argtypes
    lib.stbl_kc11_pack.argtypes = [ptr,ptr,ptr,i,i,u,u,u,i,ptr]
    lib.stbl_kc11_pack_host.argtypes = lib.stbl_kc11_pack.argtypes
    sms = kh.kh11_sms()
    require(sms > 0,"SM count")
    kh.stbl_kc11_test_pack7.argtypes = [ptr,ptr,ptr,i,i,u,i,ptr]
    lib.stbl_kc11_back.argtypes = [ptr,ptr,i,i,u,u]
    lib.stbl_kc11_index.argtypes = [ptr,i,i,ptr]
    lib.stbl_kc11_index.restype = C.c_uint64
    kh.stbl_kc11_test_x64.argtypes = [ptr,ptr,ptr,ptr,ptr,i,i,u,u,i]
    host.kh_x64_piece.argtypes = [ptr,i,u,ptr,ptr]
    host.kh_x64_piece.restype = C.c_uint64
    kh.kh11_map.argtypes = [C.c_size_t,C.POINTER(ptr),C.POINTER(ptr)]
    kh.kh11_stream.argtypes = [C.POINTER(ptr)]
    kh.kh11_unmap.argtypes = kh.kh11_close_stream.argtypes = [ptr]
    lib.stbl_kc14_resources.argtypes = [C.POINTER(i)]*4
    regs, smem, blocks, max_threads = (i() for _ in range(4))
    require(lib.stbl_kc14_resources(*map(C.byref,(regs,smem,blocks,max_threads)))==0,"fused resources")
    report["kc14_resources"] = dict(regs=regs.value, static_smem=smem.value, blocks_per_sm=blocks.value,
                                    theoretical_occupancy=blocks.value*256/max_threads.value)
    rows, k, slot = g["rows"], g["k"], g["kc10_slot"]
    count, piece = rows*k, 2 << 20
    expected = report["kc10"]["matrices"]
    cs = scales[0].nbytes
    side = ((cs+rows+127)//128)*128 + (count//1024)*908
    poison = np.full(len(weights)*slot+256,0xa5,np.uint8)
    dest = put(poison)
    g["kc11"], g["kc11_slot"] = dest, slot
    oldslot = g["p7_slot"]
    baseline = put(np.zeros(oldslot,np.uint8))
    lay = report["lay"]
    results = []
    rng = random.Random(21129)
    def mapped(n):
        h,d = ptr(),ptr()
        require(kh.kh11_map(n,C.byref(h),C.byref(d)),"cudaHostAlloc")
        return h,d.value
    wh,wd = mapped(count)
    slots = max(1,(count+piece-1)//piece)
    hh,hd = mapped(slots*2*piece)
    scratch_host,scratch = mapped(piece)
    gt = np.empty(2048,np.uint32)
    gd_pool = put(np.zeros((slots,2048),np.uint32))
    lib.stbl_kc14_fused.argtypes = [ptr,ptr,ptr,ptr,i,i,i,u,u,u,i,ptr]
    fused_dst = put(poison[:slot+256].copy())
    fused_old = put(np.zeros(oldslot,np.uint8))
    timed_dst = put(np.zeros(slot,np.uint8))
    coded_dst = put(np.full(slot,0xa5,np.uint8))
    streams = [ptr(),ptr()]
    for st in streams:
        require(kh.kh11_stream(C.byref(st)),"cudaStreamCreate")
    try:
        for j,(w,scale) in enumerate(zip(weights,scales)):
            meta = np.empty(lib.stbl_kc11_index(None,rows,k,None),np.uint8)
            require(lib.stbl_kc11_index(w.ctypes.data,rows,k,meta.ctypes.data)==len(meta),"metadata size")
            md = put(meta)
            offsets = meta[rows:].view("<u4")
            cap = int(offsets[-1])
            used = expected[j]["bytes"]
            require(used == side+cap+8 and max(meta[:rows]) <= 64,"manifest vs oracle")
            ref = g["kc10_host"][j*slot:(j+1)*slot]
            dst = dest+j*slot
            C.memmove(wh,w.ctypes.data,count)
            order = list(range(0,count,piece))
            rng.shuffle(order)
            if len(order)>1 and order == sorted(order):
                order.reverse()
            pieces = []
            for t,first in enumerate(order):
                nb = min(piece,count-first)
                require(lib.stbl_kc11_pack(wd+first,dst,md,rows,k,first,nb,cap,8,streams[t%2])==0,"pack/shuffle")
                if first == 0:
                    require(kh.kh_h2d(dst,scale.ctypes.data,cs),"companion scales")
            require(kh.kh_sync(),kh.kh_err())
            # Retry a completed piece on the other stream. Never race two writes to one byte.
            retry = order[0]
            require(lib.stbl_kc11_pack(wd+retry,dst,md,rows,k,retry,min(piece,count-retry),cap,8,streams[1])==0 and kh.kh_sync(),
                    "retry completed piece")
            buf = np.empty(slot+256,np.uint8)
            require(kh.kh_d2h(buf.ctypes.data,dst,buf.nbytes),"read slot and guard")
            require(np.array_equal(buf[:used],ref[:used]) and np.all(buf[used:]==0xa5),
                    f"kc11 shuffled bytes matrix {j}, order {order}")
            for first in sorted(order):
                nb = min(piece,count-first)
                back = np.empty(nb,np.uint8)
                require(lib.stbl_kc11_back(dst,back.ctypes.data,rows,k,first,nb)==0 and
                        np.array_equal(back,w.ravel()[first:first+nb]),"cache check")
            # The x64 cursor always spans a full physical piece. The 128x1152 edge
            # keeps its original slot, row bases and oracle; pad only the coded input.
            physical_lgk = 11 if count < piece else k.bit_length()-1
            source = w
            if count < piece:
                source = np.zeros((piece >> physical_lgk,1 << physical_lgk),np.uint8)
                source[:rows,:k] = w
            orig = g["p7_host"][j*oldslot:(j+1)*oldslot]
            eoffs = np.frombuffer(orig,dtype="<u4",count=rows+1,offset=lay[1])
            coded = {}
            for first in order:
                q = first//piece
                n = host.kh_x64_piece(source.ctypes.data+first,physical_lgk,int(eoffs[first//k]),
                                      hh.value+q*2*piece,gt.ctypes.data)
                require(0 < n <= 2*piece-64,"x64 input plus read-ahead")
                gd = gd_pool + q*gt.nbytes
                require(kh.kh_h2d(gd,gt.ctypes.data,gt.nbytes),"decode table")
                coded[first] = (hd+q*2*piece,gd,n)
            def fused(first, st, target, blocks):
                ip, table, _ = coded[first]
                return lib.stbl_kc14_fused(ip,table,target,md,rows,k,physical_lgk,first,min(count-first,piece),cap,blocks,st)
            require(kh.kh_h2d(fused_dst,poison.ctypes.data,slot+256),"fused poison")
            require(kh.kh_h2d(fused_dst,scale.ctypes.data,cs) and kh.kh_sync(),"fused scales")
            for t,first in enumerate(order):
                # A one-block grid also exercises reuse of CTA-local state across stripes.
                require(fused(first,streams[t%2],fused_dst,1 if t%2==0 else 8)==0,"fused shuffled launch")
            def check_fused(phase):
                require(kh.kh_sync() and kh.kh_d2h(buf.ctypes.data,fused_dst,slot+256),phase+" readback")
                require(np.array_equal(buf[:used],ref[:used]) and np.all(buf[used:]==0xa5),
                        f"{phase} vs encoder, matrix {j}, order {order}")
            check_fused("fused shuffled")
            require(fused(order[0],streams[1],fused_dst,8)==0,"fused retry launch")
            check_fused("fused retried")
            if count >= piece:
                # Same mapped FP8 input and default stream, actual x64 PACK headers.
                lgk = k.bit_length()-1
                zeros = np.zeros(oldslot,np.uint8)
                require(kh.kh_h2d(baseline,zeros.ctypes.data,oldslot),"P7 clear")
                require(kh.kh_h2d(fused_old,zeros.ctypes.data,oldslot),"fused P7 clear")
                require(kh.kh_h2d(coded_dst,poison.ctypes.data,slot),"coded kc10 clear")
                require(kh.kh_h2d(coded_dst,scale.ctypes.data,cs),"coded kc10 scales")
                for first in order:
                    r, nr = first//k,piece//k
                    ip,gd,n = coded[first]
                    arm = {
                        "x64_fused": lambda: fused(first,None,fused_dst,8),
                        "x64_kc11": lambda: kh.stbl_kc11_test_x64(ip,gd,scratch,coded_dst,md,rows,lgk,first,cap,1),
                        "x64_p7": lambda: kh.stbl_kc11_test_x64(ip,gd,scratch,fused_old,md,rows,lgk,first,cap,0),
                        "kc11": lambda: lib.stbl_kc11_pack(wd+first,timed_dst,md,rows,k,first,piece,cap,sms,None),
                        "p7": lambda: kh.stbl_kc11_test_pack7(ip,wd+first,baseline,rows,lgk,first,8,None),
                    }
                    times = {a:[] for a in arm}
                    for trial in range(6):
                        arms = list(arm)
                        for a in arms[trial%len(arms):]+arms[:trial%len(arms)]:
                            kh.kh_pre(1,0,0,0)
                            rc = arm[a]()
                            us = kh.kh_post()*1000
                            require(rc==0 and us>0 and kh.kh_sync(),"transcode timing")
                            if trial: times[a].append(us)
                    end = first+piece == count
                    band = int(offsets[(first+piece)//8192])-int(offsets[first//8192])
                    escapes = int(eoffs[r+nr])-int(eoffs[r])
                    medians = {a:float(np.median(v)) for a,v in times.items()}
                    pieces.append({"first":first, "x64_bytes":n, "times_us":times,
                        "median_us":medians, "x64_delta_us":medians["x64_kc11"]-medians["x64_p7"],
                        "x64_fused_minus_p7_us":medians["x64_fused"]-medians["x64_p7"],
                        "x64_fused_scratch_read":0,"x64_fused_scratch_written":0,
                        "x64_kc11_scratch_read":piece, "x64_kc11_scratch_written":piece,
                        "logical_read":{"x64_fused":n+gt.nbytes+nr+4*(piece//8192+1),
                                        "kc11":piece+nr+4*(piece//8192+1),"p7":piece+nr+32*(4+4+2*2)},
                        "logical_written":{"x64_fused":piece//1024*908+nr+band+8*end,
                                           "kc11":piece//1024*908+nr+band+8*end,
                                           "p7":piece*7//8+5*nr+escapes+4*end}})
                    # Reuse a previously populated slot, alternating a CPU/raw FP8 source
                    # and a GPU entropy-decoded source within this same matrix.
                    if first == order[0]:
                        require(kh.kh_h2d(dst,poison.ctypes.data,slot),"evicted slot poison")
                        require(kh.kh_h2d(dst,scale.ctypes.data,cs),"mixed companion scales")
                    if (first//piece)%2:
                        rc = kh.stbl_kc11_test_x64(ip,gd,scratch,dst,md,rows,lgk,first,cap,1)
                    elif first == 0:
                        rc = lib.stbl_kc11_pack_host(w.ctypes.data,dst,md,rows,k,first,piece,cap,8,streams[0])
                    else:
                        rc = lib.stbl_kc11_pack(wd+first,dst,md,rows,k,first,piece,cap,8,streams[0])
                    require(rc==0 and kh.kh_sync(),"mixed routes")
                require(kh.kh_d2h(buf.ctypes.data,dst,slot),"read reused mixed slot")
                require(np.array_equal(buf[:used],ref[:used]) and np.all(buf[used:slot]==0xa5),"mixed slot vs encoder")
                # p7::encode_rows may speculatively write after the live escapes.
                live = lay[2]+int(eoffs[-1])
                for old in (baseline,fused_old):
                    require(kh.kh_d2h(zeros.ctypes.data,old,oldslot),"read P7 destination")
                    require(np.array_equal(zeros[:live],orig[:live]),"GPU P7 vs P7 encoder")
                require(kh.kh_d2h(buf.ctypes.data,coded_dst,slot),"read x64 kc10 destination")
                require(np.array_equal(buf[:used],ref[:used]) and np.all(buf[used:slot]==0xa5),"x64 vs kc10 encoder")
            results.append({"bytes":used,"max_base":int(max(meta[:rows])),"side":cap,"index_bytes":len(meta),"pack_block_cap":sms,
                            "order":order,"fused_bytes_ok":True,"fused_retry_ok":True,"fused_physical_lgk":physical_lgk,"shuffled_bytes_ok":True,"cache_check_ok":True,"pieces":pieces})
    finally:
        for st in streams: kh.kh11_close_stream(st)
        kh.kh11_unmap(wh)
        kh.kh11_unmap(hh)
        kh.kh11_unmap(scratch_host)
    report["kc11"] = results
