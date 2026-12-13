// All instruments, data and replays are simulated. No real hardware was used.
const story = document.getElementById('scroll-story');
if (story) mountStory(story);

function mountStory(root) {
  const media = matchMedia('(prefers-reduced-motion: no-preference) and (min-height: 621px)');
  const native = CSS.supports('animation-timeline: --ss-beat') &&
    CSS.supports('view-timeline: --ss-beat block') &&
    CSS.supports('view-timeline-inset: 0px 0px') &&
    CSS.supports('animation-range: contain 0% contain 100%');
  const beats = root.querySelectorAll('.ss-beat');
  const pin = root.querySelector('.ss-scene');
  const active = new Map();
  const changed = [];
  let frame = null;
  let top = 0;
  let height = 0;
  const observer = !native && 'IntersectionObserver' in window ? new IntersectionObserver(entries => {
    if (!media.matches) return;
    for (const entry of entries) {
      if (entry.isIntersecting) active.set(entry.target, -1);
      else active.delete(entry.target);
    }
    schedule();
  }) : null;

  function schedule() {
    if (active.size && frame === null) frame = requestAnimationFrame(render);
  }

  function clamp(value) {
    return Math.max(0, Math.min(1, value));
  }

  function render() {
    frame = null;
    for (const [beat, previous] of active) {
      const bounds = beat.getBoundingClientRect();
      const travel = Math.max(1, bounds.height - height + top);
      const progress = clamp((top - bounds.top) / travel);
      if (progress === previous) continue;
      active.set(beat, progress);
      changed.push(beat);
    }
    for (const beat of changed) beat.style.setProperty('--ss-progress', active.get(beat));
    changed.length = 0;
  }

  function measure() {
    top = parseFloat(getComputedStyle(pin).top) || 0;
    height = document.documentElement.clientHeight;
    schedule();
  }

  function configure() {
    if (media.matches && (native || observer)) {
      root.dataset.ssMotion = native ? 'native' : 'fallback';
      if (observer) {
        measure();
        for (const beat of beats) observer.observe(beat);
        window.addEventListener('scroll', schedule, { passive: true });
        window.addEventListener('resize', measure);
      }
    } else {
      delete root.dataset.ssMotion;
      if (frame !== null) cancelAnimationFrame(frame);
      frame = null;
      observer?.disconnect();
      active.clear();
      window.removeEventListener('scroll', schedule);
      window.removeEventListener('resize', measure);
    }
  }

  media.addEventListener('change', configure);
  configure();
}
