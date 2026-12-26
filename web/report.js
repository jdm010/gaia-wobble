'use strict';
function renderAudit() {
  const gate = $('recipe').value;
  const rows = auditRows.filter((r) => r.gate === gate && r.window === $('windowMode').value);
  const key = $('criterion').value;
  const scored = rows.filter((r) => r.status === 'Scored');
  const wins = scored.filter((r) => r.orbit[key] < Math.min(r.single[key], r.acceleration[key]));
  const usable = rows.filter((r) => r.held >= Number($('minimum').value));
  $('auditSummary').textContent =
    rows.length +
    ' real Gaia stars, ' +
    scored.length +
    ' with test visits (' +
    scored.filter((r) => r.held >= 5).length +
    ' with at least five). A circular orbit predicts best for ' +
    wins.length +
    ' of ' +
    scored.length +
    ' tested stars.';
  $('criterionHelp').textContent =
    key === 'nll'
      ? 'Joint negative log predictive density per test visit. Lower is better.'
      : 'Root mean square prediction error in milliarcseconds. Lower is better.';
  const body = $('auditBody');
  body.replaceChildren();
  for (const r of usable) {
    const tr = body.insertRow();
    const values = ['single', 'acceleration', 'orbit'].map((k) => r[k]?.[key] ?? null);
    const cells = [
      r.id === '637329067477530368' ? 'HD 81040' : r.id,
      r.held + ' / ' + r.training,
      r.span?.toFixed(2) ?? '\u2013',
      ...values.map((v) => v?.toFixed(3) ?? '\u2013'),
      r.orbit?.period.toFixed(1) ?? '\u2013',
      r.fullPeriod?.toFixed(1) ?? '\u2013',
    ];
    cells.forEach((v, i) => {
      const td = i === 0 ? document.createElement('th') : tr.insertCell();
      if (i === 0) {
        td.scope = 'row';
        td.title = r.id;
        tr.append(td);
      } else {
        td.className = 'num';
      }
      td.textContent = v;
      if (i >= 3 && i < 6 && r.status === 'Scored' && values[i - 3] === Math.min(...values))
        td.className = 'num best';
    });
  }
}
for (const key of ['recipe', 'minimum', 'criterion', 'windowMode']) $(key).onchange = renderAudit;
renderAudit();
