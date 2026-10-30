/**
 * Baixa as fontes do Google Fonts e as grava em public/fonts/ como woff2,
 * gerando src/styles/fonts.css com @font-face apontando para caminhos locais.
 *
 * O app roda offline: depender da CDN do Google significa que a tipografia
 * escolhida simplesmente nao carrega sem internet. Rode este script uma vez
 * (com internet) e o resultado fica versionado no repositorio.
 *
 *   node scripts/fetch-fonts.mjs
 */
import { mkdir, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const FONT_DIR = resolve(ROOT, "public/fonts");
const CSS_OUT = resolve(ROOT, "src/styles/fonts.css");

// UA moderno => Google devolve woff2 (o formato mais enxuto).
const UA =
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";

// Portugues precisa de latin-ext (ã, õ, ç ficam em latin; mas acentos raros e
// aspas tipograficas caem em latin-ext), entao mantemos os dois subsets.
const KEEP_SUBSETS = new Set(["latin", "latin-ext"]);

const FAMILIES = [
  {
    // Display: serifa "wonky" e quente. Carrega a personalidade do produto.
    id: "Fraunces",
    url: "https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&display=swap"
  },
  {
    // Leitura: serifa desenhada para tela, usada no corpo das respostas.
    id: "Newsreader",
    url: "https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap"
  },
  {
    // Chrome da interface: grotesca utilitaria para labels, botoes e numeros.
    id: "Archivo",
    url: "https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&display=swap"
  }
];

/** Divide o CSS do Google em blocos @font-face, cada um com seu comentario de subset. */
function parseFaces(css) {
  const faces = [];
  // O Google prefixa cada bloco com um comentario: /* latin-ext */
  const re = /\/\*\s*([\w-]+)\s*\*\/\s*@font-face\s*\{([^}]+)\}/g;
  let match;
  while ((match = re.exec(css)) !== null) {
    const [, subset, body] = match;
    const pick = (prop) => body.match(new RegExp(`${prop}:\\s*([^;]+);`))?.[1]?.trim() ?? "";
    const url = body.match(/url\(([^)]+)\)/)?.[1] ?? "";
    faces.push({
      subset,
      url,
      family: pick("font-family").replace(/['"]/g, ""),
      style: pick("font-style") || "normal",
      weight: pick("font-weight") || "400",
      stretch: pick("font-stretch"),
      unicodeRange: pick("unicode-range")
    });
  }
  return faces;
}

function fileNameFor(face) {
  const italic = face.style === "italic" ? "-italic" : "";
  return `${face.family.toLowerCase().replace(/\s+/g, "-")}-${face.weight}${italic}-${face.subset}.woff2`;
}

async function main() {
  await mkdir(FONT_DIR, { recursive: true });
  await mkdir(dirname(CSS_OUT), { recursive: true });

  const blocks = [];
  let downloaded = 0;

  for (const family of FAMILIES) {
    const res = await fetch(family.url, { headers: { "User-Agent": UA } });
    if (!res.ok) throw new Error(`Falha ao buscar CSS de ${family.id}: HTTP ${res.status}`);
    const faces = parseFaces(await res.text()).filter((face) => KEEP_SUBSETS.has(face.subset));

    if (!faces.length) throw new Error(`Nenhum subset utilizavel encontrado para ${family.id}`);

    for (const face of faces) {
      const fileName = fileNameFor(face);
      const binary = await fetch(face.url, { headers: { "User-Agent": UA } });
      if (!binary.ok) throw new Error(`Falha ao baixar ${fileName}: HTTP ${binary.status}`);
      await writeFile(resolve(FONT_DIR, fileName), Buffer.from(await binary.arrayBuffer()));
      downloaded += 1;

      blocks.push(
        [
          "@font-face {",
          `  font-family: "${face.family}";`,
          `  font-style: ${face.style};`,
          `  font-weight: ${face.weight};`,
          face.stretch ? `  font-stretch: ${face.stretch};` : null,
          "  font-display: swap;",
          `  src: url("/fonts/${fileName}") format("woff2");`,
          `  unicode-range: ${face.unicodeRange};`,
          "}"
        ]
          .filter(Boolean)
          .join("\n")
      );
    }
    console.log(`${family.id}: ${faces.length} arquivos`);
  }

  const header = [
    "/*",
    " * Gerado por scripts/fetch-fonts.mjs -- nao editar a mao.",
    " * Fontes servidas localmente para o app funcionar 100% offline.",
    " */",
    ""
  ].join("\n");

  await writeFile(CSS_OUT, `${header}${blocks.join("\n\n")}\n`);
  console.log(`\nOK: ${downloaded} arquivos em public/fonts/ e fonts.css gerado.`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
