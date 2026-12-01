import "./globals.css";

export const metadata = {
  title: "Bearing fault diagnosis · AIP491",
  description: "Bearing fault diagnosis with CWT images and physics features: official results and precomputed examples (VI / EN).",
};

export default function RootLayout({ children }) {
  return (
    <html lang="vi">
      <body>{children}</body>
    </html>
  );
}
