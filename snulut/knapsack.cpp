// Exact multiple-choice knapsack for nonnegative additive distortion.
// Each row in loss is an edge, columns are alternative encodings.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {
struct Choice { int index, cost; double loss; };
struct Row {
    std::vector<Choice> options;
    int64_t minimum = 0;
    int lo = 0, hi = 0;
    size_t offset = 0;
};

// D_i[t] = min_k D_(i-1)[t-extra_i,k] + loss_i,k. One *upper bound*
// on the sum of costs, not an equality. Equal losses keep the first
// (cheaper) option, and equal cost + loss keeps the lowest input index.
template<class Tag>
void step(const Row &r, const double *__restrict__ prev, double *__restrict__ next,
          Tag *__restrict__ trace) {
    const auto &opts = r.options;
    constexpr Tag zero=0;
    std::fill_n(trace, r.hi - r.lo + 1, zero);
    for (int t = r.lo; t <= r.hi; ++t) next[t] = prev[t] + opts[0].loss;
    for (size_t j=1; j<opts.size(); ++j) {
        const int c=opts[j].cost;
        const double err = opts[j].loss;
        const int lower = std::max(r.lo,c);
        for (int t=lower; t<=r.hi; ++t) {
            double alt=prev[t-c]+err;
            const bool better = alt < next[t];
            next[t] = better ? alt : next[t];
            trace[t-r.lo] = better ? static_cast<Tag>(j) : trace[t-r.lo];
        }
    }
}

template<class Tag>
int solve(std::vector<Row>& rows, const std::vector<int64_t>& query, int *out,
          int64_t maxcost, int64_t low, int64_t high) {
    int64_t running = 0;
    size_t count = 0;
    for (Row &r : rows) {
        running += r.options.back().cost;
        r.offset = count;
        // Outside [lo,hi] the prefix either cannot be queried during
        // backtracking, or has reached its lowest attainable loss.
        r.lo = std::max<int64_t>(0, low-(maxcost-running));
        r.hi = std::min(high,running);
        count += r.hi-r.lo+1;
    }
    std::vector<Tag> trace(count);
    std::vector<double> prev(high+1), next(high+1);
    int last=0;
    for (const Row &r:rows) {
        // Costs beyond all useful upgrades give the same optimum.
        std::fill(prev.begin()+last+1,prev.begin()+r.hi+1,prev[last]);
        step(r,prev.data(),next.data(),trace.data()+r.offset);
        prev.swap(next);
        last=r.hi;
    }
    for (int64_t budget:query) {
        for (size_t e=rows.size();e--;) {
            const Row &r=rows[e];
            size_t j=0;
            if (budget >= maxcost) {
                j=r.options.size()-1;
            } else if (budget>0) {
                budget=std::min<int64_t>(budget,r.hi);
                if (budget<r.lo) return 4;
                j=trace[r.offset + budget-r.lo];
                budget-=r.options[j].cost;
            }
            out[e]=r.options[j].index;
        }
        out+=rows.size();
    }
    return 0;
}
} // namespace

extern "C" int snulut_knapsack(int edges, int columns, int n, const double *loss,
                             const int *cost, const int64_t *budget, int *out) {
    try {
        std::vector<int> order(columns);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return cost[a]<cost[b];});
        int64_t base=0;
        int divisor=0;
        size_t max_options=0;
        std::vector<Row> rows(edges);
        for (int e=0;e<edges;++e) {
            Row &row=rows[e];
            auto &opts=row.options;
            for (int i:order) {
                double d=loss[static_cast<size_t>(e)*columns+i];
                if (d>=std::numeric_limits<double>::infinity()) continue;
                if (!opts.empty() && d>=opts.back().loss) continue;
                if (!opts.empty() && cost[i]==opts.back().cost) opts.pop_back();
                opts.push_back({i,cost[i],d});
            }
            if (opts.empty()) return 1;
            row.minimum=opts.front().cost;
            base+=row.minimum;
            for (Choice &v:opts) {
                v.cost-=row.minimum;
                divisor=std::gcd(divisor,v.cost);
            }
            max_options=std::max(max_options,opts.size());
        }
        if (!divisor) divisor=1;
        int64_t total=0;
        for (Row &r:rows) {
            for (Choice &v:r.options) v.cost/=divisor;
            total+=r.options.back().cost;
        }
        int64_t low=total, high=0;
        std::vector<int64_t> query(n);
        for (int i=0;i<n;++i) {
            if (budget[i] < base) return 1;
            int64_t t=(budget[i]-base)/divisor;
            query[i]=t;
            if (t>0 && t<total) {
                low=std::min(low,t);
                high=std::max(high,t);
            }
        }
        if (!high) low=0;
        if (high>=std::numeric_limits<int>::max()) return 2;
        if (max_options<=256) return solve<uint8_t>(rows,query,out,total,low,high);
        return solve<uint16_t>(rows,query,out,total,low,high);
    } catch (...) { return 3; }
}
