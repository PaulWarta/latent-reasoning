"""
v6-Modell: kleiner Transformer (wie GPT-2: Pre-LN, GELU, 2 Layer, 8 Köpfe, 768 Dim.), eigene Implementierung,
weil die Aufmerksamkeit eine Sondermaske braucht:

  Folge = [n*n Raster-Felder] [Q] [x_1 .. x_C]
  - Raster-Felder sehen sich gegenseitig (bidirektional), aber nie Q oder die Gedanken.
  - Q und die Gedanken sehen das ganze Raster und alle früheren Gedanken (kausal).
  Weil das Raster die Gedanken nie sieht, ist Neuberechnung pro Gedanke identisch zu einem KV-Cache.

Eingabe-Embedding eines Feldes: F[feld] + Zeile[z] + Spalte[s] + Wand[4 Bits] (+ Start, falls Start-Feld).
  F[feld] ist die 2D-Position (Feld-ID zeile*8+spalte, also über Labyrinthgrößen hinweg dieselbe).
Position k hinter dem Raster bekommt zusätzlich Schritt[k] (k = 0 ist Q).

Modi:
  coconut: x_k = Ausgabe (nach ln_f) an Position k-1  -> kontinuierliche Gedanken
  pause:   x_k = fester Pause-Vektor
  ohne:    C = 0, nur Q
  cot:     explizites Reasoning: x_k = diskretes Token "bisher erreichte Felder" (Menge, 0/1 pro Feld), eingebettet als
           Summe der Feld-Embeddings / sqrt(Größe). Training mit Teacher Forcing (Gold-Mengen = BFS-Schichten),
           Inferenz autoregressiv: Menge = Felder mit Score > 0 an der vorigen Position. Kein Rückkanal außer der Menge.
Auslesen ("tied" wie bei GPT-2): Score(Feld) = h . F[feld] + b; > 0 heißt "erreichbar".
Jede Position hinter dem Raster liefert so eine Vorhersage -> bei Coconut ist das direkt die Heatmap eines Gedankens.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from generator import N_MAX


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, maske, cache=None):
        """cache: None oder Liste [K, V] früherer Positionen dieses Layers; wird um die neuen Positionen erweitert."""
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if cache is not None:
            if cache:
                k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
            cache[:] = [k, v]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=maske)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.ln2(x))


class RasterModell(nn.Module):
    def __init__(self, n_layer=2, n_head=8, d=768, k_max=32, n_max=N_MAX):
        super().__init__()
        self.n_max = n_max   # größtes Raster (Standard 8); bestimmt Feld-, Zeilen- und Spalten-Embeddings
        self.feld = nn.Embedding(n_max * n_max, d)
        self.zeile, self.spalte = nn.Embedding(n_max, d), nn.Embedding(n_max, d)
        self.wand = nn.Embedding(16, d)
        self.schritt = nn.Embedding(k_max + 1, d)
        self.start, self.q, self.pause = (nn.Parameter(torch.randn(d) * 0.02) for _ in range(3))
        # v6z (zielgerichtet): Markierung für die beiden Ziel-Kandidaten Z und X (gleicher Vektor für beide,
        # das Modell sieht also nur "hier ist ein Kandidat", nicht welcher erreichbar ist)
        # Null-Start: verbraucht keine Zufallszahlen -> Initialisierung alter Configs bleibt bitgleich
        self.ziel = nn.Parameter(torch.zeros(d))
        # Ponder (Modell wählt die Zahl der Gedanken selbst): Stopp-Wahrscheinlichkeit nach jeder Position,
        # lambda_k = sigmoid(h_k . halt_w + halt_b). Ohne Zufallszahlen initialisiert (alte Inits bleiben bitgleich).
        self.halt_w = nn.Parameter(torch.zeros(d))
        self.halt_b = nn.Parameter(torch.tensor(-2.0))
        # uhr=False: alle Gedanken bekommen dasselbe Schritt-Embedding (schritt[1]) -> Modell kann nicht mitzählen.
        # Buffer im state_dict -> wird mit dem Checkpoint geladen; alte Checkpoints: Standard True.
        self.register_buffer("uhr", torch.tensor(True))
        self.blocks = nn.ModuleList(Block(d, n_head) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.bias = nn.Parameter(torch.zeros(1))
        # Gedanken kommen nach ln_f mit Norm ~sqrt(D) zurück, Eingabe-Embeddings haben ~1 -> lernbarer Faktor,
        # startet so, dass ein Gedanke anfangs so groß ist wie eine normale Eingabe (sonst kollabierte das Training).
        self.g_skala = nn.Parameter(torch.tensor(1.0 / math.sqrt(d)))
        self.apply(self._init)
        for b in self.blocks:   # GPT-2: Residual-Projektionen kleiner initialisieren
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * n_layer))
            nn.init.normal_(b.mlp[2].weight, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def feld_ids(self, n, dev):
        z, s = torch.meshgrid(torch.arange(n, device=dev), torch.arange(n, device=dev), indexing="ij")
        return (z * self.n_max + s).reshape(-1), z.reshape(-1), s.reshape(-1)

    def raster(self, wand, start, n, ziele=None):
        """ziele: None oder (B, 2) lokale Feld-Indizes von Z und X -> beide bekommen die Ziel-Markierung."""
        fid, z, s = self.feld_ids(n, wand.device)
        x = self.feld(fid) + self.zeile(z) + self.spalte(s)            # (n*n, D)
        x = x.unsqueeze(0) + self.wand(wand)                            # (B, n*n, D)
        ist_start = F.one_hot(start, n * n).unsqueeze(-1).to(x.dtype)
        x = x + ist_start * self.start
        if ziele is not None:
            x = x + F.one_hot(ziele, n * n).sum(1).unsqueeze(-1).to(x.dtype) * self.ziel
        return x

    def lauf(self, x, R):
        L = x.shape[1]
        i = torch.arange(L, device=x.device)
        maske = torch.where(i[:, None] < R, i[None, :] < R, i[None, :] <= i[:, None])
        for b in self.blocks:
            x = b(x, maske)
        return self.ln_f(x)

    def auslesen(self, h, n):
        fid, _, _ = self.feld_ids(n, h.device)
        return h @ self.feld(fid).T + self.bias                         # (B, K, n*n)

    def weiter(self, x_neu, caches, P):
        """Neue Positionen (B, m, D) hinter P gecachten Positionen: sehen alles Gecachte und sich kausal."""
        m = x_neu.shape[1]
        i, j = torch.arange(m, device=x_neu.device), torch.arange(P + m, device=x_neu.device)
        maske = (j[None, :] < P) | (j[None, :] - P <= i[:, None])
        for b, c in zip(self.blocks, caches):
            x_neu = b(x_neu, maske, c)
        return self.ln_f(x_neu)

    def menge_einbetten(self, m, n):
        """m: (B, K, n*n) mit 0/1 -> Eingabe-Vektor eines CoT-Tokens (B, K, D)"""
        fid, _, _ = self.feld_ids(n, m.device)
        return (m @ self.feld(fid)) / m.sum(-1, keepdim=True).clamp(min=1).sqrt()

    def forward(self, wand, start, n, modus, C, stoerung=None, ziele=None, mengen=None):
        """Rückgabe: logits (B, C+1, n*n) für Position Q, x_1 .. x_C; gedanken (B, C, D) oder None.
        Das Raster wird einmal gerechnet (KV-Cache), danach nur noch die neuen Positionen; identisch zu lauf()."""
        R = n * n
        x = self.raster(wand, start, n, ziele)
        caches = [[] for _ in self.blocks]
        for b, c in zip(self.blocks, caches):          # Raster: bidirektional
            x = b(x, None, c)
        q = (self.q + self.schritt.weight[0]).expand(x.shape[0], 1, -1)
        if modus == "ohne" or C == 0:
            return self.auslesen(self.weiter(q, caches, R), n), None
        if modus == "pause":
            p = (self.pause + self.schritt.weight[1:C + 1]).expand(x.shape[0], -1, -1)
            return self.auslesen(self.weiter(torch.cat([q, p], 1), caches, R), n), None
        if modus == "cot":
            if mengen is not None:     # Teacher Forcing: Gold-Mengen (B, C, n*n) als Eingabe, alles parallel
                x_cot = self.menge_einbetten(mengen, n) + self.schritt.weight[1:C + 1]
                return self.auslesen(self.weiter(torch.cat([q, x_cot], 1), caches, R), n), None
            h, ausgaben = self.weiter(q, caches, R), []
            for k in range(C):        # autoregressiv: eigene diskrete Menge wird das nächste Token
                ausgaben.append(h)
                m = (self.auslesen(h, n) > 0).to(h.dtype)
                h = self.weiter(self.menge_einbetten(m, n) + self.schritt.weight[k + 1], caches, R + 1 + k)
            ausgaben.append(h)
            return self.auslesen(torch.cat(ausgaben, 1), n), None
        assert modus == "coconut", modus
        h, ausgaben, gedanken = self.weiter(q, caches, R), [], []
        for k in range(C):
            ausgaben.append(h)
            if stoerung is not None:
                h = stoerung(k, h)
            gedanken.append(h)
            s = self.schritt.weight[k + 1] if self.uhr else self.schritt.weight[1]
            h = self.weiter(h * self.g_skala + s, caches, R + 1 + k)
        ausgaben.append(h)
        self.letzte_h = torch.cat(ausgaben, 1)          # (B, C+1, D) für den Stopp-Ausgang (Ponder)
        return self.auslesen(torch.cat(ausgaben, 1), n), torch.cat(gedanken, 1)

    def halt(self, H):
        """Stopp-Logits (B, K) aus den Ausgaben H (B, K, D) an Q, G1..GC"""
        return H @ self.halt_w + self.halt_b

    def forward_voll(self, wand, start, n, modus, C):
        """Referenz ohne Cache (ganze Folge pro Gedanke neu), nur zum Testen."""
        R = n * n
        x = self.raster(wand, start, n)
        q = (self.q + self.schritt.weight[0]).expand(x.shape[0], 1, -1)
        if modus == "ohne" or C == 0:
            return self.auslesen(self.lauf(torch.cat([x, q], 1), R)[:, R:], n)
        if modus == "pause":
            p = (self.pause + self.schritt.weight[1:C + 1]).expand(x.shape[0], -1, -1)
            return self.auslesen(self.lauf(torch.cat([x, q, p], 1), R)[:, R:], n)
        folge, ausgaben = torch.cat([x, q], 1), []
        for k in range(C):
            h = self.lauf(folge, R)[:, -1:]
            ausgaben.append(h)
            s = self.schritt.weight[k + 1] if self.uhr else self.schritt.weight[1]
            folge = torch.cat([folge, h * self.g_skala + s], 1)
        ausgaben.append(self.lauf(folge, R)[:, -1:])
        return self.auslesen(torch.cat(ausgaben, 1), n)
