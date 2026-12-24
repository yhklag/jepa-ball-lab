// 每个线程预演一个动作和一个候选世界。相遇以带符号的时间和高度保存，正为反弹。
#pragma OPENCL FP_CONTRACT OFF
kernel void routes(global const float2* input, global const float* walls,
                   global float* output, int A, int K, int stride) {
    int id = get_global_id(0);
    int row = id/(A*K), a = id/K % A, k = id % K;
    // 第51课额外传每个候选的独立等待时间。首推后预演第二推归零直到第48帧。
    // 第52课传入两次等待、末推向量及第15/16帧的目标距离平方。
    int horizon = stride == 5;
    int flexible = stride == 6 || horizon;
    input += row*(A+4+flexible*A+horizon*(A+1));
    float2 p = input[0], v = input[1], goal = input[2];
    int start = (int)input[3].x, count = (int)input[3].y;
    int delay = flexible ? (int)input[4+a].x : (16/(A/count-1))*(a/count);
    int steps = horizon ? 64 : (flexible && start == 0 ? 48 : 32);
    int tail = horizon ? (int)input[4+a].y : 0;
    global const float* w = walls+24*(row*K+k);
    float2 events[16];
    int n = (int)w[7];
    for(int j=0; j<n; ++j) events[j] = (float2)(w[8+2*j],w[9+2*j]);
    int pattern = 0;
    float2 prev = horizon ? input[4+2*A] : (float2)(1e6f);
    float best = 1e6f;
    for (int i=0; i<steps; ++i) {
        if(i == delay) v += input[4+flexible*A+horizon*(A+1)+a];
        if(horizon && i == 32+max(0,tail)) {
            float2 u = input[4+A+a];
            if(tail<0) {
                u = (goal-p)/(float)(-tail)-v;
                u /= max(1.f, length(u)/1.4f);
            }
            v += u;
        }
        float dt = v.x == 0 ? -1.f : (w[0]-p.x)/v.x;
        if (dt>0 && dt<=1) {
            float y = p.y+dt*v.y, t = start+i+dt;
            float shift = w[3]*(t-w[6]*(max(0.f,t-w[4])-max(0.f,t-w[5])));
            int hit = y >= w[1]+shift && y <= w[2]+shift;
            if(n<16) events[n++] = (float2)(hit ? t : -t, y);
            if(hit) {
                pattern |= 1<<(i/8);
                p.x = 2*w[0]-p.x;
                v.x = -v.x;
            }
        }
        p += v;
        int2 left = p < 1.6f, right = p > 30.4f;
        p = select(p, 3.2f-p, left);
        p = select(p, 60.8f-p, right);
        v = select(v, -v, left | right);
        float2 e = p-goal;
        float d = e.x*e.x+e.y*e.y;
        best = min(best,max(max(prev.x,prev.y),d));
        prev = (float2)(prev.y,d);
    }
    // 在每个方向上 q=y-vt 的变化不超过 2.64 格，穿过时只能在同一端外侧。
    float2 lo = (float2)(-.095f,.062f), hi = (float2)(-.062f,.095f);
    if(k<K/2) for(int j=0; j<n; ++j) {
        float t = fabs(events[j].x), y = events[j].y;
        if(events[j].x>0) {
            lo = max(lo,(y-22.6f)/t);
            hi = min(hi,(y-9.4f)/t);
        } else {
            int2 upper = y-t*(float2)(-.0785f,.0785f)<16.f;
            lo = select(lo,max(lo,(y-10.6f+1e-6f)/t),upper);
            hi = select(min(hi,(y-21.4f-1e-6f)/t),hi,upper);
            // 穿过点反推到零时刻后，必须在所有反弹点的同一侧。
            for(int l=0; l<n; ++l) if(events[l].x>0) {
                float delta = t-events[l].x;
                float2 r = ((y-events[l].y)+select((float2)(-1e-6f),(float2)(1e-6f),upper))/delta;
                int2 lower = upper ^ (int2)(delta < 0 ? -1 : 0);
                lo = select(lo,max(lo,r),lower);
                hi = select(min(hi,r),hi,lower);
            }
        }
    }
    output[id*stride] = sqrt(best);
    output[id*stride+1] = (float)pattern;
    output[id*stride+2] = all(lo>hi) ? 1.f : 0.f;
    float2 room = max(0.f,hi-lo);
    output[id*stride+3] = 1.f-(room.x+room.y)/.066f;
    if(horizon) output[id*stride+4] = fabs(v.x);
    if(stride == 6) {
        output[id*stride+4] = (float)(n-(int)w[7]);
        output[id*stride+5] = fabs(v.x);
    }
}
