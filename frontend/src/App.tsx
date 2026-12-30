import { useCallback, useEffect, useMemo, useState } from "react";
import { createHttpBackendPort } from "./api/port";
import { Icon } from "./components/Icon";
import { ThrottlePill } from "./components/Primitives";
import { AuthScreen } from "./screens/AuthScreen";
import { BuyNotScreen } from "./screens/BuyNotScreen";
import { ClosetScreen } from "./screens/ClosetScreen";
import { ScannerSheet } from "./screens/ScannerSheet";
import { SettingsScreen } from "./screens/SettingsScreen";
import { StyleMeScreen } from "./screens/StyleMeScreen";
import { useOnlineStatus } from "./utils/pwa";
import {
  createWardrobeWorkspace,
  type WardrobeWorkspace,
} from "./workspace/wardrobeWorkspace";
import { WorkspaceProvider, useWorkspace } from "./workspace/WorkspaceContext";

export type Tab = "closet" | "style-me" | "buy-not" | "settings";

const VALID_TABS = new Set<Tab>(["closet", "style-me", "buy-not", "settings"]);

function parseHash(): { tab: Tab; scanOpen: boolean } {
  if (typeof window === "undefined") {
    return { tab: "closet", scanOpen: false };
  }
  const raw = window.location.hash.replace(/^#/, "");
  if (raw === "scan") {
    return { tab: "closet", scanOpen: true };
  }
  if (VALID_TABS.has(raw as Tab)) {
    return { tab: raw as Tab, scanOpen: false };
  }
  return { tab: "closet", scanOpen: false };
}

function userInitials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "FA";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

export interface AppProps {
  workspace?: WardrobeWorkspace;
  initialTab?: Tab;
}

export function App({ workspace: workspaceProp, initialTab }: AppProps = {}) {
  const workspace = useMemo(
    () => workspaceProp ?? createWardrobeWorkspace(createHttpBackendPort()),
    [workspaceProp],
  );
  return (
    <WorkspaceProvider workspace={workspace}>
      <AppShell initialTab={initialTab} />
    </WorkspaceProvider>
  );
}

function AppShell({ initialTab }: { initialTab?: Tab }) {
  const online = useOnlineStatus();
  const { workspace, state } = useWorkspace();
  const { user, booting, bootError, loadError, throttled } = state;

  const [tab, setTab] = useState<Tab>(() => initialTab ?? parseHash().tab);
  const [scanOpen, setScanOpen] = useState<boolean>(() => parseHash().scanOpen);
  const [lastTabBeforeScan, setLastTabBeforeScan] = useState<Tab>("closet");

  useEffect(() => {
    void workspace.bootstrap();
  }, [workspace]);

  // Sync URL hash for tab navigation and back-button / iOS edge-swipe closing of ScannerSheet
  useEffect(() => {
    function handleHashChange() {
      const parsed = parseHash();
      if (parsed.scanOpen) {
        setScanOpen(true);
      } else {
        setScanOpen(false);
        setTab(parsed.tab);
      }
    }
    window.addEventListener("hashchange", handleHashChange);
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, []);

  const navigateTab = useCallback((next: Tab) => {
    setScanOpen(false);
    setTab(next);
    if (window.location.hash !== `#${next}`) {
      window.location.hash = `#${next}`;
    }
  }, []);

  const openScan = useCallback(() => {
    setLastTabBeforeScan(tab);
    setScanOpen(true);
    if (window.location.hash !== "#scan") {
      window.location.hash = "#scan";
    }
  }, [tab]);

  const closeScan = useCallback(() => {
    setScanOpen(false);
    if (window.location.hash === "#scan") {
      if (window.history.length > 1) {
        window.history.back();
      } else {
        window.location.hash = `#${lastTabBeforeScan}`;
      }
    }
  }, [lastTabBeforeScan]);

  if (booting) {
    return (
      <main className="flex min-h-dvh items-center justify-center bg-light-background text-light-on-background dark:bg-dark-background dark:text-dark-on-background">
        <div className="flex flex-col items-center gap-3">
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-light-primary text-sm font-semibold tracking-wider text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary">
            FA
          </div>
          <p className="text-xs text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Loading wardrobe...
          </p>
        </div>
      </main>
    );
  }

  if (bootError) {
    return (
      <main className="flex min-h-dvh items-center justify-center bg-light-background px-4 text-light-on-background dark:bg-dark-background dark:text-dark-on-background">
        <div className="w-full max-w-sm rounded-2xl border border-light-outline bg-light-surface p-6 text-center dark:border-dark-outline dark:bg-dark-surface">
          <p className="text-sm font-medium text-light-on-surface dark:text-dark-on-surface">
            {bootError}
          </p>
          <button
            type="button"
            onClick={() => void workspace.bootstrap()}
            className="mt-4 inline-flex min-h-[44px] items-center justify-center rounded-xl bg-light-primary px-5 text-sm font-medium text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary"
          >
            Retry
          </button>
        </div>
      </main>
    );
  }

  if (!user) {
    return <AuthScreen />;
  }

  const navItems: Array<{
    id: Tab | "scan";
    label: string;
    icon: "checkroom" | "auto_awesome" | "add" | "shopping_bag" | "settings";
    onClick: () => void;
    active: boolean;
  }> = [
    {
      id: "closet",
      label: "Closet",
      icon: "checkroom",
      onClick: () => navigateTab("closet"),
      active: !scanOpen && tab === "closet",
    },
    {
      id: "style-me",
      label: "Style Me",
      icon: "auto_awesome",
      onClick: () => navigateTab("style-me"),
      active: !scanOpen && tab === "style-me",
    },
    {
      id: "scan",
      label: "Scan",
      icon: "add",
      onClick: openScan,
      active: scanOpen,
    },
    {
      id: "buy-not",
      label: "Buy/Not",
      icon: "shopping_bag",
      onClick: () => navigateTab("buy-not"),
      active: !scanOpen && tab === "buy-not",
    },
    {
      id: "settings",
      label: "Settings",
      icon: "settings",
      onClick: () => navigateTab("settings"),
      active: !scanOpen && tab === "settings",
    },
  ];

  const closetNode = (compact: boolean) => (
    <ClosetScreen
      onOpenScan={openScan}
      onOpenStyleMe={() => navigateTab("style-me")}
      compact={compact}
    />
  );

  return (
    <div className="min-h-dvh w-full bg-light-background text-light-on-background dark:bg-dark-background dark:text-dark-on-background lg:flex">
      {/* Desktop persistent left sidebar rail (>= lg) */}
      <aside className="hidden lg:sticky lg:top-0 lg:flex lg:h-dvh lg:w-[220px] lg:shrink-0 lg:flex-col lg:border-r lg:border-light-outline lg:bg-light-surface lg:p-4 dark:lg:border-dark-outline dark:lg:bg-dark-surface">
        <div className="flex items-center gap-2.5 px-1">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-light-primary text-xs font-semibold tracking-wider text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary">
            FA
          </div>
          <span className="font-headline text-base font-semibold tracking-tight text-light-on-surface dark:text-dark-on-surface">
            Fashun
          </span>
        </div>

        <nav aria-label="Primary navigation" className="mt-6 flex flex-1 flex-col gap-1">
          {navItems.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={item.onClick}
              className={`flex min-h-[44px] w-full items-center gap-3 rounded-xl px-3 text-sm font-medium transition-colors ${
                item.id === "scan"
                  ? "my-1 bg-light-primary text-light-on-primary hover:opacity-90 dark:bg-dark-primary dark:text-dark-on-primary"
                  : item.active
                    ? "bg-light-cutout-well text-light-on-surface dark:bg-dark-cutout-well dark:text-dark-on-surface"
                    : "text-light-on-surface-variant hover:bg-light-cutout-well/60 hover:text-light-on-surface dark:text-dark-on-surface-variant dark:hover:bg-dark-cutout-well/60 dark:hover:text-dark-on-surface"
              }`}
            >
              <Icon name={item.icon} className="h-5 w-5" filled={item.active} />
              <span>{item.id === "scan" ? "+ Scan" : item.label}</span>
            </button>
          ))}
        </nav>

        {throttled && (
          <div className="mb-3">
            <ThrottlePill onClick={() => navigateTab("settings")} />
          </div>
        )}

        <div className="flex items-center gap-2.5 border-t border-light-outline pt-3 dark:border-dark-outline">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-light-cutout-well text-xs font-semibold text-light-on-cutout-well dark:bg-dark-cutout-well dark:text-dark-on-cutout-well">
            {userInitials(user.display_name)}
          </div>
          <div className="min-w-0">
            <p className="truncate text-xs font-semibold text-light-on-surface dark:text-dark-on-surface">
              {user.display_name}
            </p>
            <p className="truncate text-[11px] text-light-on-surface-variant dark:text-dark-on-surface-variant">
              {user.email}
            </p>
          </div>
        </div>
      </aside>

      {/* Main content area */}
      <main className="mx-auto w-full max-w-[430px] flex-1 px-4 pb-28 pt-5 lg:max-w-6xl lg:px-8 lg:pb-10 lg:pt-8">
        {!online && (
          <div
            role="status"
            className="mb-4 inline-flex w-full items-center gap-2 rounded-xl bg-light-warning-container px-3 py-2 text-xs font-medium text-light-on-warning-container dark:bg-dark-warning-container dark:text-dark-on-warning-container"
          >
            <Icon name="wifi_off" className="h-4 w-4 shrink-0" />
            <span>You&apos;re offline — cached UI available, syncing paused.</span>
          </div>
        )}

        {loadError && (
          <div
            role="alert"
            className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl bg-light-error-container px-3.5 py-2.5 text-xs font-medium text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container"
          >
            <span>{loadError}</span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => void workspace.loadWorkspaceData()}
                className="min-h-[32px] rounded-lg border border-current/30 px-2.5 font-semibold"
              >
                Retry
              </button>
              <button
                type="button"
                aria-label="Dismiss load error"
                onClick={() => workspace.dismissLoadError()}
                className="flex h-8 w-8 items-center justify-center rounded-lg hover:bg-black/5 dark:hover:bg-white/10"
              >
                <Icon name="close" className="h-4 w-4" />
              </button>
            </div>
          </div>
        )}

        {tab === "closet" && closetNode(false)}

        {tab === "style-me" && (
          <div className="lg:grid lg:grid-cols-12 lg:gap-8">
            <div className="lg:col-span-5">
              <StyleMeScreen onOpenSettings={() => navigateTab("settings")} />
            </div>
            <div className="hidden lg:col-span-7 lg:block">{closetNode(true)}</div>
          </div>
        )}

        {tab === "buy-not" && (
          <BuyNotScreen onOpenSettings={() => navigateTab("settings")} />
        )}

        {tab === "settings" && <SettingsScreen />}
      </main>

      {/* Mobile fixed 5-item safe-area bottom nav (< lg) */}
      <nav
        aria-label="Mobile navigation"
        className="fixed inset-x-0 bottom-0 z-40 border-t border-light-outline bg-light-surface/95 px-2 pt-1.5 backdrop-blur-md pb-[max(10px,env(safe-area-inset-bottom))] dark:border-dark-outline dark:bg-dark-surface/95 lg:hidden"
      >
        <div className="mx-auto grid max-w-[430px] grid-cols-5 items-center">
          {navItems.map((item) => {
            if (item.id === "scan") {
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-label="Scan garment"
                  onClick={item.onClick}
                  className="mx-auto flex h-11 w-11 items-center justify-center rounded-full bg-light-primary text-light-on-primary shadow-sm transition-transform active:scale-95 dark:bg-dark-primary dark:text-dark-on-primary"
                >
                  <Icon name="add" className="h-6 w-6" />
                </button>
              );
            }
            return (
              <button
                key={item.id}
                type="button"
                onClick={item.onClick}
                className={`flex min-h-[44px] min-w-[44px] flex-col items-center justify-center gap-0.5 rounded-lg text-[11px] font-medium transition-colors ${
                  item.active
                    ? "text-light-on-surface dark:text-dark-on-surface"
                    : "text-light-on-surface-variant dark:text-dark-on-surface-variant"
                }`}
              >
                <Icon name={item.icon} className="h-5 w-5" filled={item.active} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </div>
      </nav>

      {/* ScannerSheet modal / sheet */}
      {scanOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Scan garment"
          className="fixed inset-0 z-50 flex items-end justify-center bg-black/50 backdrop-blur-xs lg:items-center lg:p-6"
        >
          <div className="max-h-[92dvh] w-full max-w-[520px] overflow-y-auto rounded-t-3xl border border-light-outline bg-light-background p-4 pb-[max(16px,env(safe-area-inset-bottom))] shadow-xl dark:border-dark-outline dark:bg-dark-background lg:rounded-3xl lg:p-6">
            <ScannerSheet
              mode="closet_draft"
              onClose={closeScan}
              onCommitted={closeScan}
            />
          </div>
        </div>
      )}
    </div>
  );
}
