import { type FormEvent, useState } from "react";
import { ApiError, apiFetch, type User } from "../api/client";

type AuthMode = "login" | "register";

interface AuthResponse {
  user: User;
  access_token: string;
}

export function AuthScreen({ onAuth }: { onAuth: (user: User) => void }) {
  const [mode, setMode] = useState<AuthMode>("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const endpoint =
        mode === "login" ? "/api/v1/auth/login" : "/api/v1/auth/register";
      const body =
        mode === "login"
          ? { email: email.trim(), password }
          : {
              email: email.trim(),
              password,
              display_name: displayName.trim(),
            };
      const res = await apiFetch<AuthResponse>(endpoint, {
        method: "POST",
        body: JSON.stringify(body),
      });
      onAuth(res.user);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.detail);
      } else {
        setError("Something went wrong. Please try again.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="flex min-h-dvh w-full items-center justify-center bg-light-background px-4 py-10 text-light-on-background dark:bg-dark-background dark:text-dark-on-background">
      <div className="w-full max-w-[400px] rounded-2xl border border-light-outline bg-light-surface p-6 shadow-sm dark:border-dark-outline dark:bg-dark-surface">
        <div className="flex flex-col items-center text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-light-primary text-sm font-semibold tracking-wider text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary">
            FA
          </div>
          <h1 className="mt-4 font-headline text-2xl font-semibold tracking-tight text-light-on-surface dark:text-dark-on-surface">
            Fashun Assistant
          </h1>
          <p className="mt-1 text-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">
            Warm editorial wardrobe intelligence
          </p>
        </div>

        <div
          role="tablist"
          aria-label="Authentication mode"
          className="mt-6 grid grid-cols-2 rounded-full border border-light-outline bg-light-cutout-well p-1 dark:border-dark-outline dark:bg-dark-cutout-well"
        >
          <button
            type="button"
            role="tab"
            aria-selected={mode === "login"}
            onClick={() => {
              setMode("login");
              setError(null);
            }}
            className={`min-h-[38px] rounded-full text-sm font-medium transition-colors ${
              mode === "login"
                ? "bg-light-surface text-light-on-surface shadow-xs dark:bg-dark-surface dark:text-dark-on-surface"
                : "text-light-on-surface-variant hover:text-light-on-surface dark:text-dark-on-surface-variant dark:hover:text-dark-on-surface"
            }`}
          >
            Sign In
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "register"}
            onClick={() => {
              setMode("register");
              setError(null);
            }}
            className={`min-h-[38px] rounded-full text-sm font-medium transition-colors ${
              mode === "register"
                ? "bg-light-surface text-light-on-surface shadow-xs dark:bg-dark-surface dark:text-dark-on-surface"
                : "text-light-on-surface-variant hover:text-light-on-surface dark:text-dark-on-surface-variant dark:hover:text-dark-on-surface"
            }`}
          >
            Create Account
          </button>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-4 rounded-xl bg-light-error-container px-3.5 py-2.5 text-sm text-light-on-error-container dark:bg-dark-error-container dark:text-dark-on-error-container"
          >
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} className="mt-5 space-y-4">
          {mode === "register" && (
            <div>
              <label
                htmlFor="auth-display-name"
                className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-light-on-surface-variant dark:text-dark-on-surface-variant"
              >
                Display Name
              </label>
              <input
                id="auth-display-name"
                type="text"
                required
                autoComplete="name"
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder="Alex Morgan"
                className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3.5 text-sm text-light-on-background placeholder:text-light-on-surface-variant/60 focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:placeholder:text-dark-on-surface-variant/60 dark:focus:border-dark-primary"
              />
            </div>
          )}

          <div>
            <label
              htmlFor="auth-email"
              className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-light-on-surface-variant dark:text-dark-on-surface-variant"
            >
              Email
            </label>
            <input
              id="auth-email"
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
              className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3.5 text-sm text-light-on-background placeholder:text-light-on-surface-variant/60 focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:placeholder:text-dark-on-surface-variant/60 dark:focus:border-dark-primary"
            />
          </div>

          <div>
            <label
              htmlFor="auth-password"
              className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-light-on-surface-variant dark:text-dark-on-surface-variant"
            >
              Password
            </label>
            <input
              id="auth-password"
              type="password"
              required
              minLength={mode === "register" ? 8 : undefined}
              autoComplete={
                mode === "login" ? "current-password" : "new-password"
              }
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder={mode === "register" ? "At least 8 characters" : "••••••••"}
              className="min-h-[44px] w-full rounded-xl border border-light-outline bg-light-background px-3.5 text-sm text-light-on-background placeholder:text-light-on-surface-variant/60 focus:border-light-primary focus:outline-none dark:border-dark-outline dark:bg-dark-background dark:text-dark-on-background dark:placeholder:text-dark-on-surface-variant/60 dark:focus:border-dark-primary"
            />
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="mt-2 flex min-h-[44px] w-full items-center justify-center rounded-xl bg-light-primary px-4 text-sm font-semibold text-light-on-primary transition-opacity hover:opacity-90 disabled:opacity-50 dark:bg-dark-primary dark:text-dark-on-primary"
          >
            {submitting
              ? mode === "login"
                ? "Signing in..."
                : "Creating account..."
              : mode === "login"
                ? "Sign In"
                : "Create Account"}
          </button>
        </form>
      </div>
    </main>
  );
}
