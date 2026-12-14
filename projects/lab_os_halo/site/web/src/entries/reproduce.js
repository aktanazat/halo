/* Lab OS reproduce entry. All instruments, data and replays are simulated. No real hardware was used. */
import '../css/site.css';
import '../css/terminal-cast.css';
import '../css/all-stage.css';
import '../css/design.css';
import '../css/people-reproduce.css';
import '../js/site.js';
import '../js/all-stage.js';

const consolePanel = document.querySelector('[data-console]');
if (consolePanel) {
  import('../js/terminal-cast.js').then(({ mountConsole }) => mountConsole(consolePanel)).catch(() => {
    const isArchive = document.documentElement.dataset.consoleRoute === 'archive';
    const active = consolePanel.querySelector(isArchive ? '#console-archive' : '#console-live');
    const other = consolePanel.querySelector(isArchive ? '#console-live' : '#console-archive');
    active.querySelector('[role="status"]').textContent = 'Playback is unavailable. The download link above still works.';
    const download = other.querySelector('a[download]').cloneNode();
    download.textContent = isArchive ? 'Download the submitted-model recording' : 'Download the archive recording';
    active.querySelector('.terminal-cast__output').append(download);
  });
}
