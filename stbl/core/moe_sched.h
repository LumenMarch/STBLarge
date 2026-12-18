// split_engine.py: stbl/model.cu lines 392-399, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// A learned next-layer predictor (STBL_PREDICTOR) for target layers ahead..layers-1: V [rank][dim] and
// U [experts][rank] per layer on the device, alpha per layer on the host; d holds U V x/rms(x) [n][experts].
struct Predictor {
    int ahead = 0, rank = 0;
    std::vector<float> alpha;
    float *V = nullptr, *U = nullptr, *d = nullptr, *d_h = nullptr;
};
