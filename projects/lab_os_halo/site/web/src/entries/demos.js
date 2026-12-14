/* Lab OS demos entry. All instruments, data and replays are simulated. No real hardware was used. */
import '../css/site.css';
import '../css/demos.css';
import '../components/sim-lab/sim-lab.css';
import '../css/design.css';
import '../js/site.js';
import '../components/sim-lab/sim-lab.js';

const tabGroups = [];
const tabState = () => ({ ...history.state, demoTabs: tabGroups.map(group => group.active) });

for (const group of document.querySelectorAll('[data-demo-tabs]')) {
  const list = group.querySelector('[data-tab-list]');
  const tabs = [...list.querySelectorAll('a')];
  const panels = tabs.map(tab => document.getElementById(tab.hash.slice(1)));
  const groupIndex = tabGroups.length;
  let active = 0;

  list.setAttribute('role', 'tablist');
  tabs.forEach((tab, i) => {
    const panel = panels[i];
    tab.id = `${panel.id}-tab`;
    tab.setAttribute('role', 'tab');
    tab.setAttribute('aria-controls', panel.id);
    panel.setAttribute('role', 'tabpanel');
    panel.setAttribute('aria-labelledby', tab.id);
    panel.tabIndex = 0;

    tab.addEventListener('click', event => {
      if (event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      open(i);
    });
    tab.addEventListener('keydown', event => {
      if (event.key === ' ') {
        event.preventDefault();
        open(i);
        return;
      }
      const target = {
        ArrowRight: (i + 1) % tabs.length,
        ArrowLeft: (i + tabs.length - 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      }[event.key];
      if (target == null) return;
      event.preventDefault();
      tab.tabIndex = -1;
      tabs[target].tabIndex = 0;
      tabs[target].focus();
    });
  });

  function select(index) {
    tabs.forEach((tab, i) => {
      const selected = i === index;
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
      panels[i].hidden = !selected;
    });
    active = index;
  }

  function open(index) {
    const tab = tabs[index];
    select(index);
    const method = location.hash === tab.hash ? 'replaceState' : 'pushState';
    history[method](tabState(), '', tab.hash);
  }

  function restore(target) {
    const index = target ? panels.findIndex(panel => panel.contains(target)) : -1;
    if (index >= 0) {
      const wasHidden = panels[index].hidden;
      select(index);
      if (wasHidden) target.scrollIntoView();
    } else {
      const saved = history.state?.demoTabs?.[groupIndex];
      select(panels[saved] ? saved : active);
    }
    group.dataset.tabsReady = '';
  }

  list.addEventListener('focusout', event => {
    if (!list.contains(event.relatedTarget)) {
      tabs.forEach((tab, i) => { tab.tabIndex = i === active ? 0 : -1; });
    }
  });
  tabGroups.push({ restore, get active() { return active; } });
}

function restoreTabs() {
  const target = document.getElementById(location.hash.slice(1));
  for (const group of tabGroups) group.restore(target);
  history.replaceState(tabState(), '');
}

window.addEventListener('hashchange', restoreTabs);
restoreTabs();

const widgets = document.querySelectorAll('[data-demo]');
const base = new URL('./demos/', document.baseURI);
const widgetModules = {
  'hplc.js': () => import('../components/sim-lab/demo-hplc.js'),
  'potentiostat.js': () => import('../components/sim-lab/demo-potentiostat.js'),
  'ppms.js': () => import('../components/sim-lab/demo-ppms.js'),
  'replay.js': () => import('../components/sim-lab/demo-replay.js'),
  'sim.js': () => import('../components/sim-lab/demo-reactor.js'),
  'sim_potentiostat.js': () => import('../components/sim-lab/demo-cv.js'),
};

async function loadWidget(widget) {
  const name = widget.dataset.demo;
  const fallback = widget.querySelector('.demo-fallback');
  fallback.textContent = 'Loading…';
  try {
    const response = await fetch(new URL(`${name}.json`, base));
    if (!response.ok) throw new Error(`Recording returned ${response.status}`);
    const data = await response.json();
    const module = data.module || `${name}.js`;
    if (!Object.hasOwn(widgetModules, module)) throw new Error('Invalid demo module');
    const { mount } = await widgetModules[module]();
    if (module === 'sim.js' || module === 'sim_potentiostat.js') {
      const model = await import(/* @vite-ignore */ new URL(module, base).href);
      mount(widget, data, model);
    } else mount(widget, data);
    widget.dataset.mounted = '';
  } catch (error) {
    fallback.textContent = 'This demo could not load. Refresh the page to try again.';
    widget.replaceChildren(fallback);
    console.error(`Failed to load ${name}`, error);
  }
}

if ('IntersectionObserver' in window) {
  const observer = new IntersectionObserver(entries => {
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting) continue;
      observer.unobserve(target);
      loadWidget(target);
    }
  });
  widgets.forEach(widget => observer.observe(widget));
} else {
  widgets.forEach(loadWidget);
}
