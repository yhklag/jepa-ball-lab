// 每个工作项考察一组开场、第二推和挡板假设。与 lesson38_world.move / lesson38_plan.loss 同口径。
#pragma OPENCL FP_CONTRACT OFF
float run(float2* pos, float2* speed, float2 goal, float3 wall,
          float2* tail, int* bounced) {
    float2 p = *pos, v = *speed;
    float2 d = *tail;
    float best = 1e6f;
    for (int t=0; t<16; ++t) {
        float dt = v.x == 0 ? -1 : (wall.x-p.x)/v.x;
        float y = p.y + dt*v.y;
        if (dt > 0 && dt <= 1 && y >= wall.y && y <= wall.z) {
            p.x = 2*wall.x - p.x;
            v.x = -v.x;
            *bounced = 1;
        }
        p += v;
        int2 left = p < 1.6f, right = p > 30.4f;
        p = select(p, 3.2f-p, left);
        p = select(p, 60.8f-p, right);
        v = select(v, -v, left | right);
        float2 e = p-goal;
        float distance2 = e.x*e.x + e.y*e.y;
        best = min(best, max(max(d.x,d.y), distance2));
        d = (float2)(d.y, distance2);
    }
    *pos = p;
    *speed = v;
    *tail = d;
    float r = sqrt(best);
    return (r > 2.8f ? 1.f : 0.f) + .04f*min(r,20.f);
}

kernel void routes(global const float2* input, global const float* walls,
                   global float* output, int A, int K, int stride) {
    int id = get_global_id(0);
    int row = id/(A*K), a = id/K % A, k = id % K;
    input += row*(A+8);
    float2 p = input[0], v = input[1] + input[8+a], goal = input[2];
    float3 wall = vload3(row*K+k, walls);
    float2 tail = (float2)(1e6f);
    int event = 0;
    output += id*stride;
    output[0] = run(&p, &v, goal, wall, &tail, &event);
    output[1] = (float)event;
    for(int i=0; i<stride-2; ++i) {
        float2 q = p, d = tail, push = (input[3+i]-p)/15.f-v;
        float2 speed = v + push/max(1.f, sqrt(push.x*push.x+push.y*push.y)/1.4f);
        output[2+i] = run(&q, &speed, goal, wall, &d, &event);
    }
}
