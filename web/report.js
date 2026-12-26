'use strict';
const auditView = $('auditView');
function renderAudit() {
  const gate = $('recipe').value;
  const rows = auditRows.filter((r) => r.gate === gate && r.window === $('windowMode').value);
  const key = $('criterion').value;
  const scored = rows.filter((r) => r.status === 'Scored');
  const wins = scored.filter((r) => r.orbit[key] < Math.min(r.single[key], r.acceleration[key]));
  const usable = rows.filter((r) => r.held >= Number($('minimum').value));
  $('auditSummary').textContent =
    rows.length +
    ' stars, ' +
    scored.length +
    ' with test visits, ' +
    scored.filter((r) => r.held >= 5).length +
    ' with at least five. The circular fit scores best for ' +
    wins.length +
    ' of ' +
    scored.length +
    ' tested stars across the full pilot.';
  $('criterionHelp').textContent =
    key === 'nll'
      ? 'Joint negative log predictive density per test visit. Includes linear fit uncertainty and fitted noise. Period and noise estimates are treated as fixed.'
      : 'Root mean square prediction error in milliarcseconds. This ignores differences in estimated uncertainty.';
  const body = $('auditBody');
  body.replaceChildren();
  for (const r of usable) {
    const tr = body.insertRow();
    const values = ['single', 'acceleration', 'orbit'].map((k) => r[k]?.[key] ?? null);
    const cells = [
      r.id === '637329067477530368' ? 'HD 81040' : r.id,
      r.held + ' / ' + r.training,
      r.span?.toFixed(2) ?? '—',
      ...values.map((v) => v?.toFixed(3) ?? '—'),
      r.orbit?.period.toFixed(1) ?? '—',
      r.fullPeriod?.toFixed(1) ?? '—',
    ];
    cells.forEach((v, i) => {
      const td = tr.insertCell();
      td.textContent = v;
      if (i === 0) td.title = r.id;
      if (i >= 3 && i < 6 && r.status === 'Scored' && values[i - 3] === Math.min(...values))
        td.className = 'best';
    });
  }
}
$('auditButton').onclick = () => {
  renderAudit();
  auditView.showModal();
};
for (const key of ['recipe', 'minimum', 'criterion', 'windowMode']) $(key).onchange = renderAudit;
