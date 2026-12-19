import { useFilterStore, type FilterState } from '../stores/filterStore';
import { TUTORIAL_STEPS, useTutorialStore } from '../hooks/useTutorial';
import { CATEGORY_OPTIONS, CATALYST_FILTER_OPTIONS, SPLIT_URL_KEYS, isTabId, type TabId } from './types';
import { isUploadPrivate } from './uploadPrivacy';
import { UPLOAD_STORAGE_FAILED } from './uploadStorage';

// The collector accepts a closed vocabulary. Never pass it the location, the
// store, DOM text, exception messages, stacks or any other user-supplied text.
const COLLECTOR = 'https://ahlbrecht.io/zscore/collect';
const CONTROLS = [
  'reactionTypes', 'reactantTypes', 'fgA', 'fgB', 'copperFilter', 'precomplexedFilter',
  'excludeScaleup', 'includeNullCategories', 'minEln', 'topnZscore', 'maxComponents',
  'splitSelector', 'crossFilterSelections', 'comparisonMode', 'comparisonVersion', 'activeVersion',
] as const;
const REFERRERS = [
  'github.com', 'ahlbrecht.io', 'pubs.acs.org', 'doi.org', 'google.com', 'scholar.google.com',
  'linkedin.com', 'bing.com', 'duckduckgo.com', 'x.com', 'bsky.app', 'researchgate.net',
  'pubmed.ncbi.nlm.nih.gov', 'europepmc.org', 'chatgpt.com',
];

type Control = typeof CONTROLS[number] | 'initial';
type Format = 'csv' | 'png' | 'svg';
type Failure = 'runtime' | 'promise' | 'react' | 'dataset' | 'version' | 'chart' | 'export' | 'csv' | 'storage' | 'app';
type Usage =
  | { name: 'visit' | 'analysis' | 'no_results' | 'upload' | 'pause' }
  | { name: 'dashboard'; source: 'link' | 'ui' }
  | { name: 'filters'; control: Control }
  | { name: 'chart'; tab: TabId }
  | { name: 'tutorial'; action: 'start' | 'complete' | 'exit' }
  | { name: 'export'; format: Format }
  | { name: 'failure' | 'slow'; code: Failure; format?: Format };

function selected(values: string[], choices: readonly string[]) {
  const allowed = choices.filter((choice) => values.includes(choice));
  if (allowed.length !== new Set(values).size) return undefined;
  const result = allowed.join('|');
  return result.length <= 500 ? result : undefined;
}

function slider(value: number, max: number) {
  return Number.isInteger(value) && value > 0 && value <= max ? value : undefined;
}

// Cross-filters use chart axis labels, which aren't in the dropdown index.
// Validate each pair against the corresponding column of the built-in data.
function publicCrossFilter(state: FilterState) {
  const pairs: [string, string][] = [];
  for (const column of CATEGORY_OPTIONS) {
    const choices = state.crossFilterSelections[column];
    if (!choices?.length) continue;
    const allowed = new Set(state.dataset.map((row) => row[column]));
    for (const choice of choices) {
      if (!allowed.has(choice)) return undefined;
      pairs.push([column, choice]);
    }
  }
  if (!pairs.length) return undefined;
  const encoded = JSON.stringify(pairs);
  return encoded.length <= 500 ? encoded : undefined;
}

// dropdownIndex is fetched from the published dataset, never derived from CSV
// rows. Even a handcrafted dashboard link can only report an existing option.
function publicFilters(state: FilterState) {
  const index = state.dropdownIndex;
  if (!index || !state.isFullDataLoaded) return {};
  const groups = [...new Set(Object.values(index).flatMap((entry) => entry.fg_all_options))];
  const versions = state.availableVersions.map((version) => version.id);
  return {
    reactionTypes: selected(state.reactionTypes, Object.keys(index)),
    reactantTypes: selected(state.reactantTypes, CATEGORY_OPTIONS),
    fgA: selected(state.fgA, groups),
    fgB: selected(state.fgB, groups),
    copperFilter: CATALYST_FILTER_OPTIONS.find((mode) => mode === state.copperFilter),
    precomplexedFilter: CATALYST_FILTER_OPTIONS.find((mode) => mode === state.precomplexedFilter),
    minEln: slider(state.minEln, 20),
    topnZscore: slider(state.topnZscore, 10),
    maxComponents: slider(state.maxComponents, 50),
    excludeScaleup: state.excludeScaleup === true,
    includeNullCategories: state.includeNullCategories === true,
    activeVersion: versions.find((id) => id === state.activeVersion),
    comparisonVersion: state.comparisonMode
      ? versions.find((id) => id === state.comparisonVersion) ?? 'auto'
      : undefined,
    splitSelector: Object.keys(SPLIT_URL_KEYS).find((key) => key === state.splitSelector) ?? 'combined',
    crossFilter: publicCrossFilter(state),
  };
}

function dataMode(state: FilterState) {
  if (state.uploadedDataset) return state.uploadMode === 'combine' ? 'combine' : 'replace';
  return isUploadPrivate() ? 'protected' : 'builtin';
}

export function usageData(event: Usage, state: FilterState, tutorial: boolean) {
  const mode = dataMode(state);
  const tab = event.name === 'chart' ? event.tab : state.activeTab;
  const data = {
    mode, tutorial,
    tab: isTabId(tab) ? tab : undefined,
    split: !!state.splitSelector,
    comparison: state.comparisonMode === true,
    control: event.name === 'filters' ? event.control : undefined,
    code: 'code' in event ? event.code : undefined,
    format: 'format' in event ? event.format : undefined,
    action: event.name === 'tutorial' ? event.action : undefined,
    source: event.name === 'dashboard' ? event.source : undefined,
  };
  if (mode === 'builtin' && ['filters', 'no_results', 'failure', 'slow'].includes(event.name)) {
    // Keep each event within the collector's 20-property limit. The public
    // snapshot already contains the split selector and the comparison version.
    return { ...data, split: undefined, comparison: undefined, ...publicFilters(state) };
  }
  return data;
}

function browserId() {
  const key = 'zscore-visitor';
  const id = crypto.randomUUID();
  try {
    const previous = localStorage.getItem(key);
    if (previous && /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(previous)) {
      return previous;
    }
    localStorage.setItem(key, id);
  } catch { /* Use an ephemeral ID if persistent storage is blocked. */ }
  return id;
}

let id: string | undefined;
let directLink = false;
let lastChart = '';
let lastAnalysis = 0;
let pendingFilter: ReturnType<typeof setTimeout> | undefined;

export function track(event: Usage) {
  if (!id) return;
  try {
    const data = usageData(event, useFilterStore.getState(), useTutorialStore.getState().active);
    if (event.name === 'no_results' && data.mode !== 'builtin') return;
    let referrer;
    if (event.name === 'visit' && data.mode === 'builtin' && document.referrer) {
      const host = new URL(document.referrer).hostname.replace(/^www\./, '');
      referrer = REFERRERS.find((domain) => host === domain);
    }
    const body = JSON.stringify({ id, name: event.name, release: import.meta.env.VITE_RELEASE, data, referrer });
    if (new Blob([body]).size > 6144) return;
    void fetch(COLLECTOR, {
      method: 'POST', body, headers: { 'Content-Type': 'application/json' },
      credentials: 'omit', referrerPolicy: 'no-referrer', redirect: 'error', keepalive: true,
    }).catch(() => {});
  } catch { /* A blocked collector must never break analysis or error handling. */ }
}

function scheduleFilters(control: Control) {
  clearTimeout(pendingFilter);
  // Read fresh state at send time so selecting a file during the delay also
  // suppresses public filters. The timer captures only the control's name.
  pendingFilter = setTimeout(() => track({ name: 'filters', control }), 350);
}

export function dashboardOpened() {
  if (!id) return;
  track({ name: 'dashboard', source: directLink ? 'link' : 'ui' });
  directLink = false;
  scheduleFilters('initial');
  return () => { lastChart = ''; };
}

export function analysisRendered(tab: TabId) {
  if (!id) return;
  const tutorial = useTutorialStore.getState().active;
  const chart = [tab, tutorial, dataMode(useFilterStore.getState())].join('/');
  if (chart !== lastChart) {
    lastChart = chart;
    track({ name: 'chart', tab });
  }
  if (!tutorial) {
    const now = Date.now();
    if (now - lastAnalysis > 30 * 60 * 1000) track({ name: 'analysis' });
    lastAnalysis = now;
  }
}

export function startAnalytics() {
  if (!import.meta.env.PROD || location.origin !== 'https://georg-wuitschik-roche.github.io'
    || !location.pathname.startsWith('/zScore-App/') || id || !crypto.randomUUID) return;
  id = browserId();
  directLink = location.hash.startsWith('#/dashboard');
  track({ name: 'visit' });
  // Give Umami a final timestamp even when a user simply reads a chart.
  window.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') track({ name: 'pause' });
  });
  window.addEventListener('error', () => track({ name: 'failure', code: 'runtime' }));
  window.addEventListener('unhandledrejection', () => track({ name: 'failure', code: 'promise' }));
  window.addEventListener(UPLOAD_STORAGE_FAILED, () => track({ name: 'failure', code: 'storage' }));
  useTutorialStore.subscribe((state, prev) => {
    if (state.active === prev.active) return;
    // A pending walkthrough change must not be counted as independent usage.
    clearTimeout(pendingFilter);
    const complete = prev.step === TUTORIAL_STEPS.length - 1;
    track({ name: 'tutorial', action: state.active ? 'start' : complete ? 'complete' : 'exit' });
  });
  useFilterStore.subscribe((state, prev) => {
    if (state.loadError && state.loadError !== prev.loadError) {
      track({ name: 'failure', code: prev.isLoadingVersion ? 'version' : 'dataset' });
    }
    if (!state.isFullDataLoaded || !prev.isFullDataLoaded) return;
    // URL synchronization restores the same selections in fresh arrays.
    // Ignore that round trip so it cannot overwrite the last changed control.
    const changed = CONTROLS.find((key) => {
      if (state[key] === prev[key]) return false;
      if (typeof state[key] !== 'object') return true;
      return JSON.stringify(state[key]) !== JSON.stringify(prev[key]);
    });
    if (changed) scheduleFilters(changed);
  });
}
