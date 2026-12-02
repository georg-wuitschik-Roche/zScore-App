/**
 * Plotly wrapper that uses the pre-built browser bundle (plotly.js-dist-min)
 * to avoid Vite/Rollup issues with Node.js builtins (buffer, stream, etc.).
 */

import Plotly from 'plotly.js-dist-min';
import createPlotlyComponent from 'react-plotly.js/factory';

const Plot = createPlotlyComponent(Plotly);

// Plotly events are bound via bindPlotlyEvent() in plots/plotlyEvents.ts — the
// library's onHover/onUnhover/onRelayout props do not work here.
export { Plotly };
export default Plot;
