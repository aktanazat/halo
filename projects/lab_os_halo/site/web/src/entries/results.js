/* Lab OS results entry. All instruments, data and replays are simulated. No real hardware was used. */
import '../css/site.css';
import '../css/design.css';
import '../css/results.css';
import '../css/results-experience.css';
import '../js/site.js';

const fitTables = new ResizeObserver(entries => {
  for (const { target } of entries) {
    const overflow = target.scrollWidth > target.clientWidth;
    target.toggleAttribute('data-overflow', overflow);
    target.tabIndex = overflow ? 0 : -1;
  }
});

for (const scroller of document.querySelectorAll('.results-table-scroll')) fitTables.observe(scroller);
