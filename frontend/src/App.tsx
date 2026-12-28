import { useEffect, useState } from "react";
import { apiFetch } from "./api/client";

type HealthState = "checking" | "ok" | "error";

// shortcut: full auth & 5-tab mobile UI land in M6
export function App() {
  const [health, setHealth] = useState<HealthState>("checking");

  useEffect(() => {
    let active = true;
    apiFetch<{ status: string }>("/api/v1/health")
      .then((res) => {
        if (active) setHealth(res.status === "ok" ? "ok" : "error");
      })
      .catch(() => {
        if (active) setHealth("error");
      });
    return () => {
      active = false;
    };
  }, []);

  const badge =
    health === "ok"
      ? "bg-emerald-100 text-emerald-800"
      : health === "error"
        ? "bg-rose-100 text-rose-800"
        : "bg-stone-200 text-stone-700";

  return (
    <main className="mx-auto flex min-h-screen max-w-md flex-col justify-center px-6">
      <h1 className="text-2xl font-semibold tracking-tight">Fashun Assistant</h1>
      <p className="mt-2 text-sm text-stone-600">Milestone 1 foundation is running.</p>
      <div className={`mt-4 inline-flex w-fit items-center rounded-full px-3 py-1 text-xs font-medium ${badge}`}>
        API: {health}
      </div>
    </main>
  );
}
