# this recipe's compile units with arch-specific instructions (block-scaled FP4 / FP8 MMA): built for the a target (stbl/Makefile,
# ARCHA_SRCS)
ARCHA_SRCS += $(addprefix models/inkling2/,kernels_mma.cu kernels_xfast.cu)
