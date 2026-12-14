/* Lab OS reproduce entry. All instruments, data and replays are simulated. No real hardware was used. */
import '../css/site.css';
import '../css/design.css';
import '../css/reproduce.css';
import '../js/site.js';

const consolePanel = document.querySelector('[data-console]');
if (consolePanel) {
  import('../js/terminal-cast.js').then(({ mountConsole }) => {
    mountConsole(consolePanel);
    window.addEventListener('hashchange', () => {
      const hash = location.hash;
      if (hash === '#console-live' || hash === '#console-archive') {
        document.getElementById(hash.slice(1)).scrollIntoView();
      }
    });
  }).catch(() => {
    const isArchive = location.hash === '#console-archive';
    const active = consolePanel.querySelector(isArchive ? '#console-archive' : '#console-live');
    const other = consolePanel.querySelector(isArchive ? '#console-live' : '#console-archive');
    active.querySelector('[role="status"]').textContent = 'Playback is unavailable. The download link above still works.';
    const download = other.querySelector('a[download]').cloneNode();
    download.textContent = isArchive ? 'Download the submitted-model recording' : 'Download the archive recording';
    active.querySelector('.repro-context').append(download);
  });
}
