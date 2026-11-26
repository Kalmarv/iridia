// Wave operations in a vertex program, whose lane number WebGPU has no built-in for (it gives one to compute and pixel
// programs only). Compiled with dxc -T vs_6_0 -E main (lane_vs.dxil). Each vertex writes its lane in its wave, the number
// of lanes that are active with it, and its vertex index.
float4 main(uint vertex : SV_VertexID) : SV_Position {
    return float4(WaveGetLaneIndex(), WaveActiveCountBits(true), vertex, 1);
}
