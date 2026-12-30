import {
  createContext,
  useContext,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import type { WardrobeWorkspace, WorkspaceState } from "./wardrobeWorkspace";

const WorkspaceContext = createContext<WardrobeWorkspace | null>(null);

export function WorkspaceProvider({
  workspace,
  children,
}: {
  workspace: WardrobeWorkspace;
  children: ReactNode;
}) {
  return (
    <WorkspaceContext.Provider value={workspace}>
      {children}
    </WorkspaceContext.Provider>
  );
}

export function useWorkspace(): {
  workspace: WardrobeWorkspace;
  state: WorkspaceState;
} {
  const workspace = useContext(WorkspaceContext);
  if (!workspace) {
    throw new Error("useWorkspace must be used inside a WorkspaceProvider");
  }
  const state = useSyncExternalStore(
    workspace.subscribe,
    workspace.getState,
    workspace.getState,
  );
  return { workspace, state };
}
