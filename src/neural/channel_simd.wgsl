  var total = vec4f(push, de, dw);
  total += subgroupShuffleXor(total, 16u);
  total += subgroupShuffleXor(total, 8u);
  total += subgroupShuffleXor(total, 4u);
  total += subgroupShuffleXor(total, 2u);
  total += subgroupShuffleXor(total, 1u);
  let tot = subgroupBroadcastFirst(total);
