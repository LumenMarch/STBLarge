// The draft rule's acceptance curve fitted on the request's own verified drafts (STBL_DRAFT_CAL; default 0, a recipe may default
// it on). Not a compile unit: stbl/model.cu includes it after core/drafter.h, inside the anonymous namespace.
//
// The rule (core/spec.cu draft(), STBL_CONF_MARGIN) prices draft k at P(right | the drafts before it right) =
// sigmoid(mg_w[0] conf + mg_w[1] + mg_w[2] margin) (DraftCalib; margin = top 1 - top 2 of draft k's logits + bias). The verify
// that ends a rule round (stbl_rollback) labels that round's drafts: the kept ones right, the first rejected one wrong (the ones
// after it have no label: the curve is conditional on the drafts before being right); their margins are DraftHead::top2's, still
// the round's (nothing writes it between the round and its rollback). The labels go into margin bins (kBinW wide, the last one
// open); after each labelled round (mg_w[1], mg_w[2]) is the logistic fit, by a few Newton steps from the last fit (each step
// halved until the objective does not rise), of those bins
// together with the drafter's curve at load taken as kPrior drafts spread over the margins 0, 2, 4, 6, 8: no label yet, the rule
// as before; the request's own labels outweigh the prior after about 2 rounds of 4 drafts. The confidence term stays as the
// drafter gives it: the fit is the whole curve for a drafter with no confidence output (its confidence 0: GLM-5.3-Flash's MTP,
// Hy4-flash's DFly, Qwen3.8's MTP); with one (DeepSeek-V4.1-Flash's DSpark) the confidence term is left out of the fit.
// A new request (stbl_reset) starts again from the drafter's curve; a sequence's state (stbl_state_save / load) carries the fit,
// so a conversation picks up its own. Only how many drafts are verified changes; the tokens are the greedy ones. Nothing here
// comes from anything but the request itself and the drafter's curve.
struct DraftCal {
    static constexpr int kBins = 32;
    static constexpr double kBinW = 0.5, kPrior = 10.0;
    static constexpr int kWords = 3 * kBins + 3;  // a state's share: the bins, the fit, the labels
    double right[kBins] = {}, total[kBins] = {}, msum[kBins] = {};
    double w1 = 0, w2 = 0, labels = 0;  // the current fit
    double p1 = 0, p2 = 0;               // the prior's (the drafter's curve at load)

    void start(double a, double b) { *this = DraftCal(), p1 = w1 = a, p2 = w2 = b; }
    void add(double margin, bool ok) {
        if (!(margin >= 0)) margin = 0;  // NaN too
        const int b = std::min(kBins - 1, (int)(margin / kBinW));
        right[b] += ok, total[b] += 1, msum[b] += margin, labels += 1;
    }
    void fit() {
        for (int it = 0; it < 4; it++) {
            double g0 = 0, g1 = 0, h00 = 0, h01 = 0, h11 = 0;
            auto pt = [&](double x, double y, double w) {  // y: the share right, w: the drafts
                const double p = 1 / (1 + exp(-(w1 + w2 * x))), d = w * p * (1 - p);
                g0 += w * (y - p), g1 += w * (y - p) * x, h00 += d, h01 += d * x, h11 += d * x * x;
            };
            for (int j = 0; j < 5; j++) pt(2.0 * j, 1 / (1 + exp(-(p1 + p2 * 2.0 * j))), kPrior / 5);
            for (int b = 0; b < kBins; b++)
                if (total[b] > 0) pt(msum[b] / total[b], right[b] / total[b], total[b]);
            const double det = h00 * h11 - h01 * h01;
            if (!(det > 1e-12)) return;
            // the step halved until the objective does not rise (one far label cannot run the curve off)
            const double d1 = (h11 * g0 - h01 * g1) / det, d2 = (h00 * g1 - h01 * g0) / det, l0 = loss(w1, w2);
            double t = 1;
            while (t > 1e-9 && !(loss(w1 + t * d1, w2 + t * d2) <= l0)) t *= 0.5;
            if (!(t > 1e-9)) return;
            w1 += t * d1, w2 += t * d2;
        }
    }
    // the fit's objective: the logistic loss of the prior's drafts and the bins at (a, b)
    double loss(double a, double b) const {
        auto sp = [](double z) { return z > 0 ? z + std::log1p(exp(-z)) : std::log1p(exp(z)); };
        double l = 0;
        for (int j = 0; j < 5; j++) {
            const double z = a + b * 2.0 * j;
            l += kPrior / 5 * (sp(z) - z / (1 + exp(-(p1 + p2 * 2.0 * j))));
        }
        for (int i = 0; i < kBins; i++)
            if (total[i] > 0) {
                const double z = a + b * msum[i] / total[i];
                l += total[i] * sp(z) - right[i] * z;
            }
        return l;
    }
    void save(double *o) const {
        std::copy_n(right, kBins, o), std::copy_n(total, kBins, o + kBins), std::copy_n(msum, kBins, o + 2 * kBins);
        o[3 * kBins] = w1, o[3 * kBins + 1] = w2, o[3 * kBins + 2] = labels;
    }
    void load(const double *i) {
        std::copy_n(i, kBins, right), std::copy_n(i + kBins, kBins, total), std::copy_n(i + 2 * kBins, kBins, msum);
        w1 = i[3 * kBins], w2 = i[3 * kBins + 1], labels = i[3 * kBins + 2];
    }
};
