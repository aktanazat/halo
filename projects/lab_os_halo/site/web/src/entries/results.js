/* Lab OS results entry. All instruments, data and replays are simulated. No real hardware was used. */
import '../css/site.css';
import '../css/all-stage.css';
import '../css/results.css';
import '../css/design.css';
import '../js/site.js';
import '../js/all-stage.js';
import '../js/explorer.js';
import '../js/live-data.js';

const seeds = document.getElementById('seeds');
const runRegion = seeds.querySelector('.scroll-x');
const updateOverflow = () => seeds.toggleAttribute('data-overflow', runRegion.scrollWidth > runRegion.clientWidth + 1);
const watch = new ResizeObserver(updateOverflow);
watch.observe(runRegion);
watch.observe(runRegion.querySelector('table'));
updateOverflow();
