(() => {
  const { days, planet, binary } = mimicReport.twins;
  const input = document.getElementById('flux');
  const draw = () => {
    const flux = Number(input.value);
    const scaled = binary.map((y) => (y * (50 - flux)) / 0.3);
    const error = Math.max(...scaled.map((y, i) => Math.abs(y - planet[i])));
    document.getElementById('share').textContent = flux.toFixed(2) + '%';
    document.getElementById('gap').textContent = 'Max difference ' + error.toFixed(3) + ' mas';
    const dots = (arr, r, style) =>
      arr
        .map(
          (v, i) => `<circle cx="${36 + days[i] * 0.18}" cy="${70 - v * 49}" r="${r}" ${style}/>`,
        )
        .join('');
    document.getElementById('twinPlot').innerHTML =
      '<path stroke="#d9d9d4" d="M36 21H400M36 70H400M36 119H400"/>' +
      '<g fill="#40403d" font-size="11"><text x="4" y="25">+1</text><text x="4" y="74">0</text><text x="4" y="123">−1</text><text x="35" y="140">Day 0</text><text x="340" y="140">Day 2009</text></g>' +
      dots(planet, 2, 'fill="#1f5f99"') +
      dots(scaled, 3.6, 'fill="none" stroke="#b5480f"');
  };
  input.oninput = draw;
  document.getElementById('matchFlux').onclick = () => {
    input.value = '49.7';
    draw();
  };
  draw();
})();
