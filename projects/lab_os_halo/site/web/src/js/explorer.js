/* Lab OS results explorer. All instruments, data and replays are simulated. No real hardware was used. */
/* The native disclosures contain all of the chart data and remain usable without the enhanced controls. */
const chart = document.getElementById('exp-data');
if (chart) {
  const box = chart.closest('.exp');
  const head = box.querySelector('.exp-head');
  const radios = [...head.querySelectorAll('[role="radio"]')];
  const views = radios.map(radio => chart.querySelector(`.score-view[data-view="${radio.dataset.view}"]`));
  const stock = head.querySelector('[data-toggle="stock"]');
  const previous = head.querySelector('[data-toggle="prev"]');
  let selected = 0;

  function select(index) {
    if (index === selected && views[index].open) return;
    views[selected].open = false;
    radios[selected].setAttribute('aria-checked', 'false');
    radios[selected].tabIndex = -1;

    selected = index;
    views[index].open = true;
    radios[index].setAttribute('aria-checked', 'true');
    radios[index].tabIndex = 0;
    box.dataset.view = radios[index].dataset.view;
    previous.disabled = box.dataset.view !== 'mean';
  }

  radios.forEach((radio, index) => {
    radio.addEventListener('click', () => select(index));
    radio.addEventListener('keydown', event => {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      let next;
      switch (event.key) {
        case 'ArrowRight':
        case 'ArrowDown': next = (index + 1) % radios.length; break;
        case 'ArrowLeft':
        case 'ArrowUp': next = (index + radios.length - 1) % radios.length; break;
        case 'Home': next = 0; break;
        case 'End': next = radios.length - 1; break;
        default: return;
      }
      event.preventDefault();
      select(next);
      radios[next].focus();
    });
  });

  function toggle(button, key) {
    button.addEventListener('click', () => {
      const show = button.getAttribute('aria-pressed') !== 'true';
      button.setAttribute('aria-pressed', String(show));
      box.dataset[key] = show ? '1' : '0';
    });
  }
  toggle(stock, 'showStock');
  toggle(previous, 'showPrev');

  select(Math.max(0, views.findIndex(view => view.open)));
  chart.classList.add('is-enhanced');
  head.hidden = false;
}
