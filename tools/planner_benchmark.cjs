/** Evaluate expected information on the complete grid of UI choices. */
const fs = require('node:fs');
const { planVisits } = require('../web/planner.js');
const cases = JSON.parse(
  fs.readFileSync('web/clouds.js', 'utf8').split('=')[1].trim().replace(/;$/, ''),
);
const rows = ['case,noise_mas,visit_count,planned_bits,uniform_bits,offset_days'];
let wins = 0;
for (const [idx, cloud] of cases.entries()) {
  for (const noise of [0.05, 0.15, 0.3, 0.6]) {
    for (let n = 1; n <= 5; n++) {
      const p = planVisits(cloud.samples, noise, n, 2009);
      if (p.total > p.uniform) wins++;
      rows.push(
        [idx, noise, n, p.total, p.uniform, p.visits.map((v) => v.day - 2009).join(' ')].join(','),
      );
    }
  }
}
console.log(wins, 'of', rows.length - 1, 'higher expected gains');
fs.writeFileSync('survey/plans.csv', rows.join('\n') + '\n');
