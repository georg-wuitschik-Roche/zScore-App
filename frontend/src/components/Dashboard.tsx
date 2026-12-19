import { useEffect } from 'react';
import { dashboardOpened } from '../data/analytics';
import { Navbar } from './Navbar';
import { FilterControls } from './FilterControls';
import { OptionsPanel } from './OptionsPanel';
import { AnalysisTabs } from './AnalysisTabs';
import { TutorialOverlay } from './TutorialOverlay';
import { useUrlState } from '../hooks/useUrlState';
import { useTutorialStore } from '../hooks/useTutorial';

export function Dashboard() {
  useUrlState();
  useEffect(dashboardOpened, []);
  const tutorialActive = useTutorialStore((s) => s.active);
  const tutorialStep = useTutorialStore((s) => s.step);

  return (
    <div className={`dashboard-content${tutorialActive ? ' tutorial-active' : ''}${tutorialActive && tutorialStep >= 18 && tutorialStep <= 20 ? ' tutorial-step-settings' : ''}`}>
      <Navbar />
      <FilterControls />
      <OptionsPanel />
      <AnalysisTabs />
      <TutorialOverlay />
    </div>
  );
}
