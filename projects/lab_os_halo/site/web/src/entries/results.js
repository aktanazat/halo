/* Lab OS results entry. All instruments, data and replays are simulated. No real hardware was used. */
import '../css/site.css';
import '../css/results.css';
import '../css/design.css';
import '../css/results-experience.css';
import '../js/site.js';

const tableRegions = document.querySelectorAll('.results-table-wrap');

for (const region of tableRegions) {
  const hint = region.previousElementSibling;
  const disclosure = region.closest('details');
  const table = region.querySelector('table');
  if (!hint?.matches('.results-scroll-hint') || !disclosure || !table) continue;

  const syncScrollHint = () => {
    const overflows = disclosure.open && region.scrollWidth > region.clientWidth;
    hint.hidden = !overflows;
    if (overflows) region.setAttribute('aria-describedby', hint.id);
    else region.removeAttribute('aria-describedby');
  };

  disclosure.addEventListener('toggle', syncScrollHint);
  const resizeObserver = new ResizeObserver(syncScrollHint);
  resizeObserver.observe(region);
  resizeObserver.observe(table);
  syncScrollHint();
}

function openLinkedEvidence() {
  const id = window.location.hash.slice(1);
  if (id !== 'five-run-suites' && id !== 'new-seed') return;
  const section = document.getElementById(id);
  const disclosure = section?.querySelector(':scope > details.results-details');
  if (disclosure) disclosure.open = true;
}

window.addEventListener('hashchange', openLinkedEvidence);
openLinkedEvidence();
