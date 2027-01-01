import type { ReactNode } from "react";

export type IconName =
  | "checkroom"
  | "auto_awesome"
  | "add"
  | "shopping_bag"
  | "settings"
  | "search"
  | "close"
  | "photo_camera"
  | "videocam"
  | "link_off"
  | "bolt"
  | "edit"
  | "push_pin"
  | "rainy"
  | "sunny"
  | "ac_unit"
  | "expand_more"
  | "expand_less"
  | "check"
  | "umbrella"
  | "refresh"
  | "bookmark_add"
  | "arrow_back"
  | "install_mobile"
  | "download"
  | "delete"
  | "logout"
  | "wifi_off"
  | "upload"
  | "tune"
  | "link"
  | "chevron_left"
  | "chevron_right"
  | "star"
  | "share";

interface IconProps {
  name: IconName;
  className?: string;
  filled?: boolean;
}

function renderPaths(name: IconName, filled: boolean): ReactNode {
  const fillProp = filled ? "currentColor" : "none";
  switch (name) {
    case "checkroom":
      return (
        <>
          <path d="M12 6a2 2 0 1 0-2-2" />
          <path d="M12 6v2.2L4.2 14.4A1.5 1.5 0 0 0 5.1 17h13.8a1.5 1.5 0 0 0 .9-2.6L12 8.2" fill={filled ? "currentColor" : "none"} fillOpacity={filled ? 0.14 : 0} />
        </>
      );
    case "auto_awesome":
      return (
        <>
          <path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z" fill={fillProp} />
          <path d="M19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16z" fill={fillProp} />
        </>
      );
    case "add":
      return <path d="M12 5v14M5 12h14" />;
    case "shopping_bag":
      return (
        <>
          <path d="M6 7h12l1 13H5L6 7z" fill={filled ? "currentColor" : "none"} fillOpacity={filled ? 0.16 : 0} />
          <path d="M9 7V6a3 3 0 0 1 6 0v1" />
        </>
      );
    case "settings":
      return (
        <>
          <circle cx="12" cy="12" r="3" fill={filled ? "currentColor" : "none"} />
          <path d="M19.4 15a1.6 1.6 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.6 1.6 0 0 0-1.8-.3 1.6 1.6 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.6 1.6 0 0 0-1-1.5 1.6 1.6 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.6 1.6 0 0 0 .3-1.8 1.6 1.6 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.6 1.6 0 0 0 1.5-1 1.6 1.6 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.6 1.6 0 0 0 1.8.3H9a1.6 1.6 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.6 1.6 0 0 0 1 1.5 1.6 1.6 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.6 1.6 0 0 0-.3 1.8V9a1.6 1.6 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.6 1.6 0 0 0-1.5 1z" />
        </>
      );
    case "search":
      return (
        <>
          <circle cx="11" cy="11" r="6.5" />
          <path d="M16 16l4.5 4.5" />
        </>
      );
    case "close":
      return <path d="M6 6l12 12M18 6L6 18" />;
    case "photo_camera":
      return (
        <>
          <path d="M4 8h3l2-2.5h6L17 8h3a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2z" fill={filled ? "currentColor" : "none"} fillOpacity={filled ? 0.14 : 0} />
          <circle cx="12" cy="13.5" r="3.5" />
        </>
      );
    case "videocam":
      return (
        <>
          <rect x="3" y="6.5" width="13" height="11" rx="2" fill={fillProp} fillOpacity={filled ? 0.2 : 0} />
          <path d="M16 10.5l5-3v9l-5-3z" fill={fillProp} />
        </>
      );
    case "link_off":
      return (
        <>
          <path d="M9 15l-1.5 1.5a3.5 3.5 0 0 1-5-5L5 9" />
          <path d="M15 9l1.5-1.5a3.5 3.5 0 0 1 5 5L19 15" />
          <path d="M4 4l16 16" />
        </>
      );
    case "bolt":
      return <path d="M13 2L4.5 13H11l-1 9 8.5-11H12l1-9z" fill={fillProp} />;
    case "edit":
      return (
        <>
          <path d="M4 20h4l10.5-10.5a2.1 2.1 0 0 0-3-3L5 17v3z" fill={filled ? "currentColor" : "none"} fillOpacity={filled ? 0.16 : 0} />
          <path d="M13.5 6.5l4 4" />
        </>
      );
    case "push_pin":
      return (
        <>
          <path d="M9 4h6l-1 5 3 3v2H7v-2l3-3-1-5z" fill={fillProp} />
          <path d="M12 14v7" />
        </>
      );
    case "rainy":
      return (
        <>
          <path d="M7 15h10.5a3.5 3.5 0 0 0 .4-7A5 5 0 0 0 8 7.5a3.8 3.8 0 0 0-1 7.5z" fill={filled ? "currentColor" : "none"} fillOpacity={filled ? 0.16 : 0} />
          <path d="M9 18l-1 2.5M13 18l-1 2.5M17 18l-1 2.5" />
        </>
      );
    case "sunny":
      return (
        <>
          <circle cx="12" cy="12" r="4" fill={fillProp} />
          <path d="M12 2.5v2.5M12 19v2.5M2.5 12H5M19 12h2.5M5.3 5.3L7 7M17 17l1.7 1.7M18.7 5.3L17 7M7 17l-1.7 1.7" />
        </>
      );
    case "ac_unit":
      return (
        <>
          <path d="M12 3v18M3 12h18M5.6 5.6l12.8 12.8M18.4 5.6L5.6 18.4" />
          <path d="M10 5l2 2 2-2M10 19l2-2 2 2M5 10l2 2-2 2M19 10l-2 2 2 2" />
        </>
      );
    case "expand_more":
      return <path d="M6 9l6 6 6-6" />;
    case "expand_less":
      return <path d="M6 15l6-6 6 6" />;
    case "check":
      return <path d="M5 12.5l4.5 4.5L19 7.5" />;
    case "umbrella":
      return (
        <>
          <path d="M4 12a8 8 0 0 1 16 0H4z" fill={filled ? "currentColor" : "none"} fillOpacity={filled ? 0.18 : 0} />
          <path d="M12 12v6.5a2 2 0 0 1-4 0M12 3v1" />
        </>
      );
    case "refresh":
      return (
        <>
          <path d="M20 11a8 8 0 1 0 1.4 6.5" />
          <path d="M20 5v6h-6" />
        </>
      );
    case "bookmark_add":
      return (
        <>
          <path d="M17 3H7a2 2 0 0 0-2 2v16l7-3.5L19 21v-8" fill={filled ? "currentColor" : "none"} fillOpacity={filled ? 0.14 : 0} />
          <path d="M18 4v6M15 7h6" />
        </>
      );
    case "arrow_back":
      return <path d="M19 12H5M11 18l-6-6 6-6" />;
    case "install_mobile":
      return (
        <>
          <rect x="6" y="2.5" width="12" height="19" rx="2.5" />
          <path d="M12 7.5v7M9.5 12l2.5 2.5 2.5-2.5M10.5 18.5h3" />
        </>
      );
    case "download":
      return (
        <>
          <path d="M12 4v11M7.5 10.5L12 15l4.5-4.5" />
          <path d="M5 19h14" />
        </>
      );
    case "delete":
      return (
        <>
          <path d="M4 7h16M9 7V4.5h6V7M6.5 7l1 13h9l1-13" />
          <path d="M10 11v5M14 11v5" />
        </>
      );
    case "logout":
      return (
        <>
          <path d="M10 4H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h5" />
          <path d="M15 8l4 4-4 4M9 12h10" />
        </>
      );
    case "wifi_off":
      return (
        <>
          <path d="M2 2l20 20" />
          <path d="M8.5 16.5a5 5 0 0 1 7 0M5 13a10 10 0 0 1 5.2-2.6M16.4 11.1A10 10 0 0 1 19 13M2 9.5a14.5 14.5 0 0 1 4.6-2.9M10.7 5.1A14.5 14.5 0 0 1 22 9.5" />
          <circle cx="12" cy="19.5" r="0.8" fill="currentColor" />
        </>
      );
    case "upload":
      return (
        <>
          <path d="M12 15V4M7.5 8.5L12 4l4.5 4.5" />
          <path d="M5 19h14" />
        </>
      );
    case "tune":
      return (
        <>
          <path d="M4 6h16M4 12h16M4 18h16" />
          <circle cx="9" cy="6" r="2" fill="currentColor" />
          <circle cx="15" cy="12" r="2" fill="currentColor" />
          <circle cx="10" cy="18" r="2" fill="currentColor" />
        </>
      );
    case "link":
      return (
        <>
          <path d="M10 13a4.5 4.5 0 0 0 6.4 0l2.6-2.6a4.5 4.5 0 0 0-6.4-6.4L11 5.6" />
          <path d="M14 11a4.5 4.5 0 0 0-6.4 0L5 13.6a4.5 4.5 0 0 0 6.4 6.4L13 18.4" />
        </>
      );
    case "chevron_left":
      return <path d="M15 6l-6 6 6 6" />;
    case "chevron_right":
      return <path d="M9 6l6 6-6 6" />;
    case "star":
      return (
        <path
          d="M12 3.2l2.6 5.3 5.9.9-4.3 4.1 1 5.9L12 16.6l-5.2 2.8 1-5.9-4.3-4.1 5.9-.9L12 3.2z"
          fill={fillProp}
        />
      );
    case "share":
      return (
        <>
          <path d="M12 15V3.5M8 7.5L12 3.5l4 4" />
          <path d="M5 12v6.5A1.5 1.5 0 0 0 6.5 20h11a1.5 1.5 0 0 0 1.5-1.5V12" />
        </>
      );
  }
}

export function Icon({ name, className = "w-5 h-5", filled = false }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
    >
      {renderPaths(name, filled)}
    </svg>
  );
}
