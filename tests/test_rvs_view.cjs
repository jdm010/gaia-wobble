'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'web');
const { place, profile } = require(path.join(WEB, 'rvs.js'));
const source = fs.readFileSync(path.join(WEB, 'rvs_data.js'), 'utf8');
const report = vm.runInNewContext(source.replace('const rvsReport=', 'rvsReport='), {});

test('the browser orbit matches the fitted separations', () => {
  for (const star of report.stars) {
    star.separation.forEach((value, i) => {
      const { speed } = place(star, i / star.separation.length);
      assert.ok(Math.abs(speed - value) < 0.35, `${star.label} step ${i}: ${speed} and ${value}`);
    });
  }
});

test('line profiles repeat after one orbit and stay between measured steps', () => {
  const star = report.stars[0];
  assert.deepEqual(profile(star, 0), profile(star, 1));
  const middle = profile(star, 0.5 / star.profiles.length);
  middle.forEach((y, k) => {
    const mean = (star.profiles[0][k] + star.profiles[1][k]) / 2;
    assert.ok(Math.abs(y - mean) < 1e-9);
  });
});
