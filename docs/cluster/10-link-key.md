# 10. A pre-shared key for the two links (`STBL_CLUSTER_KEY`)

Off by default. Without a key the worker's port and `expertd`'s ports take whatever reaches them, as before. With a key,
each listening end refuses every connection that does not prove it holds the same key, and each connecting end checks
the same proof from the other side. It is meant for two machines on a network that other hosts share.

**What it is not.** It authenticates a connection when it opens. It does not encrypt the link, and it does not sign the
messages that follow the handshake. A host that can only reach the ports is kept out; someone who can read or change the
link's packets is not. On a direct cable it adds nothing that the cable does not already give.

## Setting it

Both machines hold the same key, 16 to 4,096 bytes, in one of two variables:

- `STBL_CLUSTER_KEY_FILE=PATH`: a file that holds the key (newlines, spaces and tabs at its end are dropped). It must be a regular file that
  only its owner can read (`chmod 600`); another mode is an error. This is the form to prefer: the key is in no command
  line and in no unit's environment.
- `STBL_CLUSTER_KEY=KEY`: the key itself, as it is (a newline or space at its end is part of the key).

Setting both is an error. To make a key:

```bash
head -c 32 /dev/urandom | base64 > ~/.stblarge-link.key && chmod 600 ~/.stblarge-link.key
```

Copy the file to the other machine yourself (`scp -p`), then set the variable for all three processes: `expertd` and the
head on the head machine, the worker on the worker machine. The worker uses the one key for both of its links (it proves
it to `expertd` when it fills its cache and asks the head for it when the head connects). With `scripts/cluster/cluster.sh`,
set `KEY_FILE` to the file's path, the same on both machines; the launcher passes the path, never the key.

With a key set, the start lines change from "no authentication" to:

```
expertd: serving 46 shard files of MODEL_DIR on ADDR:18800 (pre-shared key: a connection must prove it holds STBL_CLUSTER_KEY; the link is not encrypted)
stbl: cluster worker: 4704 of 15360 routed experts, listening on ADDR:18700 (pre-shared key: a head must prove it holds STBL_CLUSTER_KEY; the link is not encrypted)
stbl: cluster: the worker proved that it holds this machine's STBL_CLUSTER_KEY
```

An address that means every interface is still refused, with or without a key.

## The handshake

`stbl/core/cluster_key.h` holds all of it: SHA-256 (FIPS 180-4), HMAC-SHA-256 (RFC 2104), the proof, the comparison and
the reading of the key. It needs nothing beyond libc. The engine and `expertd.cpp` include the same header, so both ends
of each link run the same code. With C the connecting end and S the listening end, before any other message:

| | message | content |
|---|---|---|
| C → S | hello | `cc`: 32 random bytes |
| S → C | chal | `cs`: 32 random bytes |
| C → S | proof | HMAC-SHA-256(key, label ‖ C's role ‖ `cc` ‖ `cs`) |
| S → C | ok | HMAC-SHA-256(key, label ‖ S's role ‖ `cc` ‖ `cs`) |

- Each proof covers both sides' challenges, so a recorded proof does not answer a new connection.
- Each proof covers its sender's role (head, worker, loader, `expertd`), so one side's proof cannot be sent back as the
  other's, and a proof from one link is not valid on the other. The label is the fixed string `STBLarge cluster link v1`.
- The listening end sends nothing made with the key until the connecting end has proved itself.
- Proofs are compared in time that does not depend on where they differ. The random bytes come from `/dev/urandom`.
- A peer that has not finished the handshake within 10 seconds is closed.

On the worker's link the four messages are `ClMsg` kinds 13 to 16 with a 32-byte payload. On `expertd`'s link they are
40-byte messages with their own magic (`STLK`), types 1 to 4, and type 5 for a refusal.

## What each mismatch does

Every case stops with a message that names the variable; none falls back to running without the key.

| Case | The connecting end | The listening end |
|---|---|---|
| head without a key, worker with one | the load fails: `the worker wants a key: set its STBL_CLUSTER_KEY (or STBL_CLUSTER_KEY_FILE) on this machine too` | logs `a peer without the key handshake ...: refused`, closes it, waits for the next head |
| head with another key | the load fails: `the worker refused this machine's key: both machines must hold the same ...` | logs `a peer with another key: refused`, closes it, keeps serving |
| head with a key, worker without one | the load fails: `the worker takes no key (code 12): it runs without one, or is an older build; ...` | answers the error code and keeps serving |
| worker without a key, `expertd` with one | the fill fails: `the expert server at ADDR wants a key: ...` | logs `a connection refused: no key handshake` |
| worker with another key | the fill fails: `the expert server at ADDR refused this machine's key: ...` | logs `a connection refused: another key` |
| worker with a key, `expertd` without one | the fill fails: `the expert server at ADDR has no key: ...` | logs that a connection wanted a key handshake |
| a peer that connects and sends nothing | | closed after 10 s (`no key handshake within 10 s` on the worker, `no key handshake in time` on `expertd`) |

## Limits

- **One head at a time.** The worker serves one connection at a time, so a peer that connects and stalls holds it for
  up to 10 seconds before it is closed. A host that keeps connecting can delay a real head; it cannot use the worker.
  `expertd` keeps its limit of 64 connections; stalled ones free their place after 10 seconds.
- **The key's strength is yours.** The handshake's messages let anyone who records them test guesses of the key at
  their own speed. Use random bytes, as in the command above, not a phrase.
- **No encryption, no message signing** (see the top of this page).

## Tests and measurements

`python3 stbl/test_cluster_key.py` needs no GPU, no weights and no RDMA. It compiles the header with the system's C++
compiler and checks SHA-256 and HMAC-SHA-256 against the published vectors and against Python's `hashlib` and `hmac`,
the proofs (another key, another role, a recorded proof, swapped challenges), and the reading of the key.

On the two machines of the [index](README.md), DeepSeek-V4.1-Flash-1017, context 262,144:

| | no key (as `main`) | the same key on every end |
|---|---|---|
| worker's fill from `expertd`, 32 connections | 82.6 GiB at 10.65 GiB/s | 82.4 GiB at 10.63 GiB/s |
| 685-token prefill, two machines, exact | 13.17 s, bit for bit `main`'s one-machine logits | 13.19 s, bit for bit |
| 15,834-token prefill, two machines, exact | 43.02 s, bit for bit | 42.85 s, bit for bit |
| 15,834-token prefill, two machines, fast | | 31.05 s, bit for bit the one-machine fast logits |
| c-hashtable, decode | | 41.0 tok/s, tokens identical to one machine on `main` |

The handshake runs once a connection (33 times at a worker's start, once at a head's), so nothing above moves.
Each mismatch of the table in "What each mismatch does" was run and gave the message shown; after each, a head with the
right key connected and its 685-token prefill was bit for bit. 70 connections that sent nothing to a keyed `expertd`: 64
were taken (its limit), all 64 were closed after 10 seconds, and a 32-connection fill with the key then ran at
10.65 GiB/s. Started by `cluster.sh` with `KEY_FILE`, the key appeared in no process's command line or environment
and in no unit's settings on either machine.
