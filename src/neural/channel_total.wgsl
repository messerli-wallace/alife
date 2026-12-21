  s_red[l] = vec4f(push, de, dw);
  workgroupBarrier();
  for (var s = 16u; s > 0u; s = s >> 1u) {
    if (l < s) { s_red[l] += s_red[l + s]; }
    workgroupBarrier();
  }
  let tot = s_red[0];
