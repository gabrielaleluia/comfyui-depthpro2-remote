# Depth Pro 2 (Hugging Face Space) para ComfyUI

[English](README.md) · **Português (Brasil)**

Custom nodes que geram depth maps com o **Depth Pro 2** da Apple usando o seu Space
`gabrielaleluia/depth-pro-2` (ZeroGPU) como backend. O ComfyUI só envia os arquivos e recebe os
resultados: **nenhum modelo é carregado localmente e a VRAM local não é usada**.

| Node | Entrada | Saída (salva do mesmo modo que entrou) | Endpoint do Space |
|---|---|---|---|
| **Depth Pro 2 (Hugging Face Space)** | `IMAGE` (uma imagem ou um lote) | `IMAGE`/`MASK` → Save Image (PNG numerados) | `/run` |
| **Depth Pro 2 Image Sequence (Hugging Face Space)** | pasta de imagens | pasta com **os mesmos nomes e formatos** (PNG→PNG 16-bit, TIFF→TIFF 16-bit, JPG→JPG, ...) | `/run`, um arquivo por chamada |
| **Depth Pro 2 Video (Hugging Face Space)** | `VIDEO` (Load Video, Create Video) ou caminho | `<nome>-depth.mp4` (cor) e/ou `<nome>-depth_gray.mp4` (cinza), **mesmo fps, áudio original** + saídas `VIDEO` | `/start_video` + `/step_video` |

## Exemplo

https://github.com/user-attachments/assets/c31a4087-0e5e-4cf3-b2b1-1eabd1c6a5b0

*Depth Pro 2 rodando no ComfyUI com estes nodes, com toda a inferência no Space do Hugging Face.*

## Como funciona

```
IMAGE (ComfyUI) ─► PNG sem perdas ─► gradio_client ─► Space /run ─► GPU do Hugging Face
                                                                   │
IMAGE / MASK ◄── conversão ◄── -depth16.png, -depth.png, -depth.npz ◄┘
```

Os nodes de imagem e de sequência usam o endpoint da aba **Imagem** do Space, identificado no `app.py`:

| | Valor |
|---|---|
| Endpoint | `/run` (função `run`, botão "Gerar depth map") |
| Entradas | `file_path` (arquivo), `model_name` (`depthpro2-s/b/l/h`), `resize_choice` (`Original (recomendado)`, `4096` … `1024`) |
| Saídas usadas | `downloads`: `-depth.png` (Turbo), `-depth16.png` (inverso 16-bit), `-depth.npz` (metros + focal); `info` (Markdown) |
| Saídas ignoradas | as duas prévias `gr.Image` (webp reduzido a 1600 px) e a barra HTML (só o texto dela vira status) |

O node de vídeo usa a aba **Vídeo** do jeito que o navegador usa: `/start_video` (mesmos três
parâmetros; o id do job fica num `gr.State`, que o `gradio_client` mantém na sessão) e depois
`/step_video` repetidamente, um bloco de GPU por chamada, até o Space responder "Concluído". É o
modo oficial *buffered* (clipes de 16 frames com 4 de sobreposição e transição suave), com o mesmo
resultado da CLI. Se o node for cancelado, ele chama `/cancel_video` para liberar o job no Space.

Antes de cada execução o node lê a API ao vivo (`view_api`) e confere se `/run` existe com esses
parâmetros e se o modelo escolhido está carregado no Space (variável `MODELS`). Se o Space mudar,
o erro diz o que mudou em vez de falhar silenciosamente.

## Arquivos

```
comfyui-depthpro2-remote/
├── __init__.py              registro dos nodes no ComfyUI
├── nodes.py                 os 3 nodes (imagem/lote, sequência, vídeo)
├── space_client.py          conexão com o Space: token, acordar, fila, timeout, retries, erros, /run
├── video_client.py          modo vídeo do Space: /start_video, /step_video, /cancel_video
├── image_utils.py           conversões IMAGE ⇄ PNG / PNG 16-bit
├── media_utils.py           sequências (nomes, formatos, 16 bits) e áudio do vídeo (ffmpeg/PyAV)
├── turbo_gray.py            vídeo Turbo do Space → vídeo em cinza (tabela turbo invertida, local)
├── requirements.txt         gradio_client 2.x e huggingface_hub 1.x (sem torch, sem modelo)
├── pyproject.toml           metadados (ComfyUI Registry / Manager)
├── config.example.json      modelo de configuração (copie para config.json)
├── .gitignore               mantém config.json (token) fora do git
├── LICENSE                  MIT (só o código deste repositório)
├── README.md / README.pt-BR.md
└── workflows/
    └── depthpro2_remote_image_sequence_video.json    imagem, sequência de imagens e vídeo num workflow só
```

## Instalação

1. Copie a pasta `comfyui-depthpro2-remote` para `ComfyUI/custom_nodes/` (ou faça `git clone` lá).
2. Instale as dependências **no Python do ComfyUI**:
   - ComfyUI portable (Windows), na pasta `ComfyUI_windows_portable`:
     ```
     python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\comfyui-depthpro2-remote\requirements.txt
     ```
   - Instalação com venv: ative o venv do ComfyUI e rode
     `pip install -r custom_nodes/comfyui-depthpro2-remote/requirements.txt`.
3. Reinicie o ComfyUI. Os nodes aparecem na categoria *Depth Pro 2* (ou procure por "Depth Pro"
   com duplo clique no canvas).

Para o áudio e a conversão para cinza dos vídeos, o node usa o `ffmpeg` (do PATH, ou o `imageio-ffmpeg` que vem com o
VideoHelperSuite) e, sem ele, o PyAV do próprio ComfyUI (só cópia, sem conversão).

## Configurar o Space e o token

**Space.** O campo `space` do node já vem com `gabrielaleluia/depth-pro-2`. Aceita também
`https://huggingface.co/spaces/dono/nome` ou a URL direta `https://dono-nome.hf.space`. Se deixar
o campo vazio, o node usa a variável de ambiente `DEPTHPRO2_SPACE` ou o `space` do `config.json`.

**Token.** Se o Space for **privado**, o token é **obrigatório** e precisa ter acesso a ele (sem
token, o Space aparece como "não encontrado"). Se for público, o token é opcional, mas
**recomendado**: sem token, o ZeroGPU conta as chamadas na cota anônima (cerca de 2 min de GPU por
dia); com token, conta na sua conta (5 min/dia free, 40 min/dia PRO). Um token **read** basta
(<https://huggingface.co/settings/tokens>). O node procura, nesta ordem:

1. variável de ambiente `DEPTHPRO2_HF_TOKEN`;
2. variável de ambiente `HF_TOKEN`;
3. `hf_token` em `config.json` na pasta do node (copie de `config.example.json`);
4. o token salvo por `hf auth login`.

O token **nunca** é um campo do node, porque os valores dos campos ficam gravados dentro do JSON do
workflow e dos PNGs salvos pelo Save Image. O `config.json` está no `.gitignore`. A forma mais
simples no Windows, se você já fez `hf auth login`, é não fazer nada. Para usar uma variável:

```
setx DEPTHPRO2_HF_TOKEN "hf_..."
```

(feche e reabra o terminal/ComfyUI depois). A primeira linha do log do node mostra de onde o
token foi lido, sem mostrar o token.

## Uso no workflow

Arraste `workflows/depthpro2_remote_image_sequence_video.json` para o canvas. Ele tem três grupos;
o 1 vem ativo e o 2 e o 3 vêm desativados (selecione os nodes do grupo e use **Ctrl+M** para
ativar). Deixe ativo só o que for usar, porque um node sem entrada válida interrompe a fila.

### 1 · Imagem ou lote

**Load Image** → `image` → `depth` em **Save Image** (ou Preview Image, ou ControlNet depth).
Um lote vindo de outro node (Load Images do VideoHelperSuite, por exemplo) também funciona: cada
imagem é uma chamada, e o Save Image grava os PNG numerados.

| Campo | Padrão | Efeito |
|---|---|---|
| `space` | `gabrielaleluia/depth-pro-2` | Space usado |
| `model` | `depthpro2-h` | H+ (mais preciso), L, B, S (mais rápido) |
| `max_resolution` | `Original (recomendado)` | Redução feita no Space; use só se faltar memória/tempo de GPU |
| `normalization` | `space` | `space`: escala do PNG 16-bit do Space (estável entre imagens); `min_max`: estica cada imagem para 0–1 |
| `invert` | não | Preto = perto |
| `match_input_size` | sim | Se o Space reduziu a imagem, a saída volta ao tamanho da entrada (desligue para receber a resolução processada) |
| `timeout_seconds` | 600 | Tempo máximo por imagem (fila + processamento) |
| `retries` | 2 | Novas tentativas em erros temporários (conexão, fila cheia, "No GPU was available") |
| `save_npz` | não | Salva a profundidade métrica (metros) + focal em `ComfyUI/output/depthpro2/` |
| `wake_timeout_seconds` | 900 | Espera do Space acordar/iniciar (ele carrega os 4 modelos na partida) |

| Saída | Tipo | Conteúdo |
|---|---|---|
| `depth` | IMAGE | Inverso da profundidade em cinza, branco = perto, do PNG **16-bit** (float, sem banding) |
| `depth_color` | IMAGE | Mapa Turbo do Space (vermelho = perto) |
| `depth_mask` | MASK | O mesmo `depth`, 1 canal |
| `focal_length_px` | FLOAT | Focal estimada (1ª imagem do lote) |
| `info` | STRING | Resumo do Space (modelo, resolução, faixa em metros, tempos) |

### 2 · Sequência de imagens (pasta → pasta)

Preencha `input_folder` com a pasta (caminho completo, ou relativo a `ComfyUI/input`). O node
envia **cada arquivo original** ao Space, então o EXIF vai junto: a orientação é respeitada e a
distância focal do EXIF é usada quando existe. As imagens seguem a ordem natural dos nomes
(`frame_2` antes de `frame_10`).

A saída vai para `ComfyUI/output/<output_subfolder>/` com **os mesmos nomes**:

| `output_format` | Arquivo de saída |
|---|---|
| `same_as_input` (padrão) | `.png` → PNG 16-bit · `.tif/.tiff` → TIFF 16-bit · `.jpg/.jpeg` → JPG 8-bit (q95) · `.webp` → WebP sem perdas · `.bmp` → BMP · `.heic/.heif` → PNG 16-bit |
| `png16` | tudo em PNG 16-bit |
| `png8` | tudo em PNG 8-bit |

Extras opcionais: `save_color` grava `<nome>-color.png` (Turbo) e `save_npz` grava `<nome>.npz`
(metros + focal). Se dois arquivos tiverem o mesmo nome com extensões diferentes (`a.jpg`, `a.png`),
a extensão entra no nome (`a_jpg.jpg`, `a_png.png`) para nada ser sobrescrito.

Com `skip_existing` (padrão), imagens que já têm depth na saída são puladas. Se a cota acabar no
meio, o erro diz quantas foram gravadas; rodar de novo continua de onde parou. O node só roda de
novo quando algo muda nas pastas de entrada ou de saída. A saída não pode ser a própria pasta de
entrada.

Saídas: `preview` (depth da primeira imagem), `output_folder`, `count` e `info`.

### 3 · Vídeo

**Load Video** → `video` do node **Depth Pro 2 Video**. Também aceita o `VIDEO` do **Create
Video** (uma sequência de `IMAGE` + fps, que assim ganha a suavização temporal do modo vídeo), ou
um caminho em `video_path` (que tem prioridade).

O resultado é `ComfyUI/output/<output_subfolder>/<nome>-depth.mp4`: H.264, mesmo fps e mesmo
número de frames do original, e com `keep_audio` o áudio do original (copiado se o MP4 aceita o
codec, convertido para AAC se não, por exemplo PCM de um `.mov`). Nada é sobrescrito: se o arquivo
existir, vira `<nome>-depth_1.mp4`. A saída `depth_video` (tipo `VIDEO`) pode ir para **Save
Video**, **Get Video Components** (frames como `IMAGE`) ou outros nodes de vídeo.

| Campo | Padrão | Efeito |
|---|---|---|
| `model` | `depthpro2-l` | o padrão do Space para vídeo; H+ consome bem mais cota |
| `max_resolution` | `Original (recomendado)` | `1920`, `1280`, `960`: muito mais rápido e barato |
| `keep_audio` | sim | áudio do original nos MP4 de depth |
| `output_mode` | `color+grayscale` | `color`: só o MP4 Turbo; `grayscale`: só o MP4 em cinza; os dois |
| `invert_gray` | não | no MP4 em cinza, preto = perto |
| `output_subfolder` | `depthpro2/video` | pasta dentro de `ComfyUI/output` (ou caminho completo) |
| `step_timeout_seconds` | 900 | limite de **cada bloco** (fila + GPU), não do vídeo inteiro |
| `retries` | 5 | novas tentativas por bloco em erros temporários |

**Vídeo em preto e branco.** O modo vídeo do Space só gera o MP4 colorido. Como ele pinta cada
pixel com uma tabela fixa de 256 cores (`turbo` do matplotlib, a mesma do Space) sobre uma escala
fixada no primeiro frame, o node desfaz a tabela localmente, na CPU, sem custo de GPU nem mudança no
Space: cada cor volta ao índice 0–255 da profundidade inversa (branco = perto, preto = infinito), a
mesma escala dos PNG 16-bit (índice / 256). O resultado é `<nome>-depth_gray.mp4` (H.264, CRF 16,
mesmo fps e áudio) e a saída `depth_video_gray`. A conversão usa o ffmpeg (filtro `lut3d`) se ele
existir, senão o PyAV do ComfyUI. Em testes com vídeo H.264 4:2:0 como o do Space, o erro ficou em
±1 nível (de 256) nas áreas lisas e em poucos níveis nas bordas fortes de profundidade.

O progresso (frames processados, %) aparece na barra do node e no console. **Cancel** no
ComfyUI cancela o job também no Space. Se o Space parar no meio (cota esgotada, por exemplo), o
MP4 parcial é salvo como `<nome>-depth_parcial.mp4` e o erro diz onde.

## Erros tratados

| Situação | Comportamento |
|---|---|
| Space dormindo / em build / iniciando | Espera até `wake_timeout_seconds`, mostrando o estado |
| Space pausado, com erro de build/runtime, inexistente | Falha imediata com a causa |
| Conexão caiu, 502/503/504, fila cheia, "No GPU was available" | Até `retries` novas tentativas (5 s, 10 s, 20 s …) |
| Cota ZeroGPU esgotada | Falha imediata, sugerindo token/PRO/espera |
| Memória da GPU do Space insuficiente | Falha imediata, sugerindo modelo menor ou `max_resolution` |
| Modelo não carregado no Space | Falha listando os modelos disponíveis |
| Endpoint/parâmetros do Space mudaram | Falha listando os endpoints encontrados |
| Demora maior que `timeout_seconds` | Cancela o job no Space e falha |

## Limitações conhecidas

- **Cota ZeroGPU.** Cada imagem é uma chamada de GPU na sua cota diária. Pela estimativa do `app.py`,
  o H+ reserva 45 s + 4 s por megapixel (máximo 120 s); o S, 15 s + 1 s/MP. Lotes grandes esgotam a
  cota rápido; para muitas imagens prefira S/B ou `max_resolution` menor.
- **Fila única.** Os endpoints de imagem e de blocos de vídeo do Space têm `concurrency_limit=1`:
  chamadas do ComfyUI e da página web esperam umas pelas outras.
- **EXIF/focal.** No node de imagem, o ComfyUI entrega pixels sem EXIF, então o Space estima a
  focal pelo modelo (FOV). O node de sequência envia os arquivos originais e não tem essa limitação.
- **Transparência.** O canal alfa é descartado; o Space trabalha em RGB.
- **Profundidade métrica.** O ComfyUI não tem um tipo padrão para metros, por isso `depth` é o inverso
  normalizado (o formato que ControlNet e previews esperam). Os metros reais ficam no NPZ
  (`save_npz`, chaves `depth` e `focallength_px`).
- **Upload.** A imagem vai como PNG sem perdas; fotos grandes (8–12 MP) geram uploads de 15–35 MB.
- **Vídeo em cinza tem 8 bits.** O MP4 em cinza é reconstruído do Turbo, então tem 256 níveis e
  pequenos erros nas bordas, onde o H.264 borra a cor. Para 16 bits por frame, extraia os frames e
  use o node de sequência (cada frame vira uma chamada independente, sem a suavização temporal, e
  custa mais cota).
- **Conversão para cinza sem ffmpeg.** O caminho com ffmpeg foi testado de ponta a ponta; o caminho
  só com PyAV usa a mesma tabela (testada), mas a codificação dele não pôde ser testada aqui. Em um
  vídeo longo, a conversão leva alguns minutos na CPU.
- **Vídeo longo.** Até 40 min (limite do Space), mas leva horas e consome muita cota; o ComfyUI
  fica ocupado com esse node até o fim. Se o Space reiniciar no meio, o job se perde (o erro avisa)
  e é preciso rodar de novo.
- **Vídeo: transformações.** Um `VIDEO` cortado/aparado no ComfyUI é regravado em MP4 antes do envio;
  o vídeo de saída sempre é MP4, mesmo que a entrada seja `.mov`/`.mkv`.
- **Primeira chamada lenta.** Com o Space dormindo, acordar e carregar os 4 modelos leva minutos.
- **Validação.** Os nodes foram testados contra um Space simulado com a mesma API do `app.py`
  (endpoints de imagem e vídeo, parâmetros, estado de sessão, generator e arquivos) e com MP4 reais
  para o áudio; a primeira execução real confirma a rede e a cota.
- **Licença.** Os pesos do Depth Pro 2 são licenciados pela Apple apenas para pesquisa não comercial (veja abaixo).

## Licença

- **Este repositório** (os nodes do ComfyUI): MIT, veja o [`LICENSE`](LICENSE). Não contém
  código da Apple nem pesos do modelo; só conversa com um Space do Hugging Face pela API Gradio.
- **Código do Depth Pro 2** (Apple): roda dentro do Space, que instala o pacote oficial
  `depth_pro_2` da Apple. Está sob a licença da Apple, no arquivo
  [`LICENSE`](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE) do
  repositório oficial.
- **Pesos do modelo** (Apple): baixados pelo Space das fontes oficiais da Apple (os repositórios
  `apple/DepthPro2-*` no Hugging Face Hub, ou a CDN da Apple) e não redistribuídos aqui. Estão sob a
  Apple Machine Learning Research Model license
  ([`LICENSE_MODEL`](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL)),
  que permite **apenas pesquisa científica não comercial e uso acadêmico**. Todo depth map
  devolvido por estes nodes vem desses pesos, então leia o `LICENSE_MODEL` antes de qualquer outro uso.

Este projeto é independente e não é afiliado, patrocinado nem endossado pela Apple.

## Créditos

O Depth Pro 2 é da Apple ML Research:
[Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth](https://arxiv.org/abs/2611.26603)
· [código oficial](https://github.com/apple-aiml-research/ml-depth-pro-2).

```bibtex
@article{DepthPro2:2026:arxiv,
  title   = {Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth},
  author  = {Peiyun Hu and Marko Mihajlovic and Lyndon Duong and Lahav Lipson and Wei Dong and Ama{\"e}l Delaunoy and Stephan R. Richter and Vladlen Koltun},
  journal = {arXiv preprint arXiv:2611.26603},
  year    = {2026}
}
```

Também usados:

- [Colormap Turbo](https://research.google/blog/turbo-an-improved-rainbow-colormap-for-visualization/)
  do Google (Apache-2.0), na amostragem do matplotlib: a tabela de 256 cores que o Space usa no
  vídeo de profundidade, embutida no `turbo_gray.py` para convertê-lo de volta para cinza.
- [Gradio](https://www.gradio.app/) / `gradio_client`, e os [Spaces](https://huggingface.co/spaces)
  do Hugging Face com ZeroGPU, que fornecem a GPU remota.
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI).
