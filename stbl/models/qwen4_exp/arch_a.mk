# this recipe's compile units with arch-specific instructions (block-scaled FP4 / FP8 MMA, e2m1 conversion): built for the a target
# (stbl/Makefile, ARCHA_SRCS), in this order on the link line
ARCHA_SRCS += $(addprefix models/qwen4_exp/,kernels_nvfp4.cu kernels_mxfp8.cu kernels_w4a16.cu kernels_xpipe.cu kernels_mxpipe.cu \
                                            kernels_w4pipe.cu kernels_shpipe.cu \
                                            kernels_vision.cu)
