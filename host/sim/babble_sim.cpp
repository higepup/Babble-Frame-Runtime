// Host simulator (scaffold). The integration step wires in RemapStage, RouterSink and WebUi.
#include "core/clock.h"
#include "state/expression_state.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

int main() {
    babble::ExpressionState raw;
    std::vector<babble::SignalId> ids;
    for (const char *n : {"jawOpen", "mouthSmileLeft", "LeftEyeLid", "LeftEyeX"})
        ids.push_back(raw.add_signal(n));
    std::vector<std::pair<babble::SignalId, babble::Signal>> batch;
    const uint64_t now = babble::mono_ns();
    for (size_t i = 0; i < ids.size(); i++)
        batch.push_back({ids[i], {float(0.5 + 0.5 * std::sin(double(i))), 1, now}});
    raw.update(batch);
    auto snap = raw.snapshot();
    for (size_t i = 0; i < snap.names.size(); i++)
        std::printf("%s = %.3f\n", snap.names[i].c_str(), snap.signals[i].value);
    return 0;
}
