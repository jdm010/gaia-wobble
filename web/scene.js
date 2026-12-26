// Project a Keplerian two-body system into a freely rotatable camera.
const camera = { yaw: -0.48, pitch: 0.18, zoom: 1 };
function drawLab(c, w, h, params, day) {
  const { mass, period, ecc, tilt } = params;
  const ca = Math.cos(camera.yaw + system.node),
    sa = Math.sin(camera.yaw + system.node);
  const cb = Math.cos(camera.pitch + (tilt * Math.PI) / 180),
    sb = Math.sin(camera.pitch + (tilt * Math.PI) / 180);
  const unit = (Math.min(w * 0.39, h * 0.33) * camera.zoom) / (1 + 0.7 * ecc);
  const q = mass / 1047.35;
  const project = (phase, k = 1) => {
    const [u, v] = keplerXY(phase, ecc);
    const x = (ca * u - sa * v * cb) * k,
      y = (sa * u + ca * v * cb) * k;
    const z = k * v * sb,
      perspective = 1 / (1 - z * 0.1);
    return [w / 2 + x * unit * perspective, h / 2 - y * unit * perspective, z, perspective];
  };
  const t = (day * tau) / period + system.phase;
  const star = project(t, q / (1 + q)),
    planet = project(t, -1 / (1 + q));
  if (mass > 0)
    for (let i = 0; i < 260; i++) {
      const p = project(t + (i * tau) / 260, -1 / (1 + q)),
        next = project(t + ((i + 1) * tau) / 260, -1 / (1 + q));
      c.lineWidth = 1.6 * p[3];
      line(
        c,
        p[0],
        p[1],
        next[0],
        next[1],
        'rgba(143,187,224,' + (0.24 + 0.7 * (i / 260) ** 4) + ')',
      );
    }
  function sun() {
    const [x, y] = star,
      r = Math.min(29, w * 0.045) * Math.sqrt(camera.zoom);
    dot(c, x, y, r, '#f2c14e');
  }
  function world() {
    if (!mass) return;
    const [x, y, , mag] = planet,
      r = mag * (8 + Math.cbrt(mass) * 3) * Math.sqrt(camera.zoom);
    c.save();
    c.translate(x, y);
    c.rotate(Math.atan2(star[1] - y, star[0] - x));
    dot(c, 0, 0, r, '#33424f');
    // Lit half faces the star, which lies along +x after the rotation.
    c.beginPath();
    c.arc(0, 0, r, -Math.PI / 2, Math.PI / 2);
    c.fillStyle = '#8fbbe0';
    c.fill();
    c.restore();
  }
  if (planet[2] < 0) {
    world();
    sun();
  } else {
    sun();
    world();
  }
  c.fillStyle = '#d0d0cc';
  c.font = '12px system-ui, sans-serif';
  c.fillText('Drag to rotate, scroll to zoom', 20, h - 80);
}
