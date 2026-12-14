/* Lab OS writeup entry. All instruments, data and replays are simulated. No real hardware was used. */
import '../css/design.css';
import '../css/site.css';
import '../css/writeup.css';
import '../js/site.js';

const contents = document.querySelector('.writeup-toc');
const sections = [...contents.querySelectorAll('a[href^="#"]')].map(link => ({
  link,
  heading: document.getElementById(link.hash.slice(1)),
}));
const root = document.documentElement;
const style = getComputedStyle(root);

let current;
let pending = false;

function syncContents() {
  pending = false;
  const { scrollHeight, clientHeight, scrollTop } = root;
  const offset = Number.parseFloat(style.scrollPaddingTop) || 0;
  const readingLine = offset + Math.min(96, clientHeight / 8);
  let next;

  // The last heading may not reach the reading line before the footer.
  if (scrollHeight - clientHeight - scrollTop <= 1) {
    next = sections.at(-1).link;
  } else {
    for (const { heading, link } of sections) {
      if (heading.getBoundingClientRect().top > readingLine) break;
      next = link;
    }
  }

  if (next === current) return;
  current?.removeAttribute('aria-current');
  next?.setAttribute('aria-current', 'location');
  current = next;
}

function queueContentsSync() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(syncContents);
}

window.addEventListener('scroll', queueContentsSync, { passive: true });
window.addEventListener('resize', queueContentsSync);
window.addEventListener('hashchange', queueContentsSync);
window.addEventListener('pageshow', queueContentsSync);
document.fonts.ready.then(queueContentsSync);

const fitScrollRegions = new ResizeObserver(entries => {
  for (const { target } of entries) {
    const overflow = target.scrollWidth > target.clientWidth;
    target.toggleAttribute('data-overflow', overflow);
    target.tabIndex = overflow ? 0 : -1;
  }
});

for (const region of document.querySelectorAll('.writeup-table, .writeup-command')) {
  fitScrollRegions.observe(region);
}
