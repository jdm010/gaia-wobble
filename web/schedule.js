'use strict';
const horizon = 2009;
const percent = (x) => (100 * x).toFixed(1) + '%';
const { raw, calibrated: adjusted, peak } = calibration;
$('reliability').textContent =
  'On 1,200 independent simulations, adjusting scores and using a ' +
  calibration.threshold.toFixed(3) +
  ' decision threshold reduced false alarms from ' +
  percent(raw.fpr) +
  ' to ' +
  percent(adjusted.fpr) +
  '. Companion recall fell from ' +
  percent(raw.recall) +
  ' to ' +
  percent(adjusted.recall) +
  '. Overall accuracy was ' +
  percent(adjusted.accuracy) +
  ' vs ' +
  percent(peak.accuracy) +
  ' for a simple peak threshold.';
for (const opt of [...$('target').options].slice(0, clouds.length)) {
  $('planTarget').add(new Option(opt.text));
}
function showPlan() {
  const samples = clouds[$('planTarget').selectedIndex].samples;
  const noise = Number($('precision').value);
  const plan = planVisits(samples, noise, Number($('budget').value), horizon);
  $('totals').innerHTML =
    '<b>Planned: ' +
    plan.total.toFixed(2) +
    ' bits</b><span>Even spacing: ' +
    plan.uniform.toFixed(2) +
    ' bits</span>';
  const max = Math.max(0.001, ...plan.curve.map((row) => row[1]));
  const X = (day) => 40 + ((day - horizon) * 590) / 730;
  const Y = (g) => 119 - (95 * g) / max;
  const path = plan.curve.map(([day, gain]) => X(day) + ',' + Y(gain)).join(' ');
  const marks = plan.visits
    .map(({ day }) => {
      const point = plan.curve.find((row) => row[0] === day);
      return '<circle cx="' + X(day) + '" cy="' + Y(point[1]) + '" r="5" fill="#b5480f"/>';
    })
    .join('');
  $('gain').innerHTML = `<g font-size="13" fill="#5c5c58" font-family="system-ui, sans-serif">
    <path stroke="#d9d9d4" d="M40 24H630M40 72H630M40 119H630"/>
    <text x="0" y="29">${max.toFixed(2)}</text><text x="15" y="122">0</text>
    <text x="40" y="141">+0 d</text><text x="315" y="141">+365 d</text><text x="588" y="141">+730 d</text>
    <polyline fill="none" stroke="#1f5f99" stroke-width="2" points="${path}"/>${marks}</g>`;
  const picks = $('picks');
  picks.replaceChildren();
  function select(btn, { day, gain }) {
    for (const b of picks.children) b.setAttribute('aria-pressed', b === btn);
    const points = samples.map(([p, a, b, f, g]) => {
      const phase = (tau * day) / p;
      return [a * Math.cos(phase) + f * Math.sin(phase), b * Math.cos(phase) + g * Math.sin(phase)];
    });
    const [c, w, h] = canvas('forecast');
    const mean = (k) => points.reduce((sum, row) => sum + row[k], 0) / points.length;
    const x = mean(0),
      y = mean(1);
    const scale =
      (0.43 * Math.min(w, h)) /
      Math.max(noise, ...points.map(([u, v]) => Math.hypot(u - x, v - y)));
    line(c, 0, h / 2, w, h / 2, '#d9d9d4');
    line(c, w / 2, 0, w / 2, h, '#d9d9d4');
    for (const [u, v] of points)
      dot(c, w / 2 + (u - x) * scale, h / 2 - (v - y) * scale, 2, '#1f5f9991');
    c.strokeStyle = orange;
    c.beginPath();
    c.arc(w / 2, h / 2, noise * scale, 0, tau);
    c.stroke();
    $('visitTitle').textContent =
      'Day +' + (day - horizon) + ': ' + gain.toFixed(2) + ' additional bits';
    $('visitDetail').textContent =
      'Dots show possible positions before new measurements. The orange circle shows one axis of noise (' +
      noise +
      ' mas). Gains account for previously selected visits in priority order.';
  }
  for (const [i, visit] of plan.visits.entries()) {
    const btn = document.createElement('button');
    btn.textContent = i + 1 + ': +' + (visit.day - horizon) + ' d';
    btn.onclick = () => select(btn, visit);
    picks.append(btn);
  }
  picks.firstChild.click();
}
$('schedule').onclick = () => {
  const idx = $('target').selectedIndex;
  $('planTarget').selectedIndex = !lab && !selected && idx < clouds.length ? idx : 0;
  $('plan').showModal();
  showPlan();
};
for (const id of ['budget', 'precision', 'planTarget']) $(id).onchange = showPlan;
