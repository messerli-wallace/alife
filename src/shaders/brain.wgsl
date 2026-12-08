// Neural controller: one MLP per individual, evaluated against that
// individual's genome row in the pool.
//
// Topology (IN -> HIDDEN -> OUT) is fixed; the weights are evolved. Growing the
// brain is a one-line change in config.rs — the dip in throughput is the only
// thing to watch, since this pass reads a full genome stride per particle.
//
// The four outputs are a decision vector, not just a force:
//   .xy  steering intent
//   .z   attack intent  (0..1) — drain neighbours, costs energy
//   .w   emit intent    (0..1) — broadcast signal, costs energy
//
// Decisions are read on the *next* tick by the passes that act on them, which
// lets predation fold into the existing neighbour loop instead of adding a
// second O(N·k) pass.

@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> genomes: array<f32>;
@group(0) @binding(3) var<storage, read> perception: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> intent: array<vec4f>;

@compute @workgroup_size(64)
fn think(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  let pt = particles[i];
  if (!is_alive(pt)) { return; }

  let base = pt.genome * GENOME_STRIDE;
  let p0 = perception[i * PERCEPTION_STRIDE];
  let p1 = perception[i * PERCEPTION_STRIDE + 1u];
  let p2 = perception[i * PERCEPTION_STRIDE + 2u];
  let p3 = perception[i * PERCEPTION_STRIDE + 3u];

  // --- sensory vector -----------------------------------------------------
  var x: array<f32, BRAIN_IN>;
  x[0] = pt.pos.x / p.world;
  x[1] = pt.pos.y / p.world;
  x[2] = pt.vel.x / p.max_speed;
  x[3] = pt.vel.y / p.max_speed;
  x[4] = p1.z;              // normalised own energy
  x[5] = p0.x;              // local density
  x[6] = p0.y;              // fraction of species 0
  x[7] = p0.z;              // fraction of species 1
  x[8] = p1.x;              // fraction of species 2
  x[9] = p1.y;              // fraction of species 3
  x[10] = p0.w;             // heading alignment of neighbours
  x[11] = 1.0;              // bias
  x[12] = p2.x;             // food here
  x[13] = p2.y;             // food gradient x
  x[14] = p2.z;             // food gradient y
  x[15] = p2.w;             // toxin here
  x[16] = p3.x;             // signal from neighbours (0..1, saturating)
  x[17] = p3.y;             // habitat fertility (-1..1 around the mean)

  // --- hidden layer -------------------------------------------------------
  var h: array<f32, BRAIN_HIDDEN>;
  for (var j = 0u; j < BRAIN_HIDDEN; j++) {
    var s = genomes[base + OFF_B1 + j];
    for (var k = 0u; k < BRAIN_IN; k++) {
      s += genomes[base + OFF_W1 + j * BRAIN_IN + k] * x[k];
    }
    h[j] = tanh(s);
  }

  // --- output layer -------------------------------------------------------
  var o: array<f32, BRAIN_OUT>;
  for (var j = 0u; j < BRAIN_OUT; j++) {
    var s = genomes[base + OFF_B2 + j];
    for (var k = 0u; k < BRAIN_HIDDEN; k++) {
      s += genomes[base + OFF_W2 + j * BRAIN_HIDDEN + k] * h[k];
    }
    o[j] = tanh(s);
  }

  let gain = genomes[base + OFF_GAIN];
  let force = vec2f(o[0], o[1]) * p.brain_scale * gain;
  let attack = (o[2] + 1.0) * 0.5;
  let emit = (o[3] + 1.0) * 0.5;

  intent[i] = vec4f(force, attack, emit);
}
