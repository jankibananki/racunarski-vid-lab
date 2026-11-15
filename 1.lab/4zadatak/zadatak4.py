from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Folder sa slikama "slika_0.png" ... "slika_4.png".
ULAZ = Path(__file__).parent / 'Zadatak 4'
IZLAZ = Path(__file__).parent / 'rezultati'
IZLAZ.mkdir(exist_ok=True)


def ukloni_periodicni_sum(slika, prag=3.0, poluprecnik=3, zastiti_centar=22):
    """Automatski pronalazi jake izolovane FFT pikove i uklanja ih."""
    # 1. Furijeova transformacija i pomeranje niske frekvencije u centar.
    spektar = np.fft.fftshift(np.fft.fft2(slika.astype(np.float64)))
    amplituda_log = np.log1p(np.abs(spektar)).astype(np.float32)

    # 2. Izdvajamo svetle tacke u odnosu na njihovu lokalnu okolinu.
    lokalna_pozadina = cv2.GaussianBlur(amplituda_log, (0, 0), sigmaX=8)
    istaknutost = amplituda_log - lokalna_pozadina

    visina, sirina = slika.shape
    cy, cx = visina // 2, sirina // 2
    yy, xx = np.ogrid[:visina, :sirina]
    udaljenost2 = (yy - cy) ** 2 + (xx - cx) ** 2

    # Centar sadrzi vazne frekvencije originalne slike; ne diramo ga.
    istaknutost[udaljenost2 < zastiti_centar ** 2] = -np.inf

    # 3. Pronalazimo lokalne maksimume iznad praga.
    maksimumi = cv2.dilate(istaknutost, np.ones((9, 9), dtype=np.uint8))
    kandidati = (istaknutost == maksimumi) & (istaknutost > prag)
    tacke = np.argwhere(kandidati)

    # 4. Uklanjamo pikove i njihove simetricne parove (realna slika -> konjugovana simetrija).
    maska = np.ones(slika.shape, dtype=np.float64)
    detektovane = set()
    for y, x in tacke:
        y, x = int(y), int(x)
        for py, px in ((y, x), ((2 * cy - y) % visina, (2 * cx - x) % sirina)):
            detektovane.add((py, px))
            cv2.circle(maska, (px, py), poluprecnik, 0, thickness=-1)

    filtrirani_spektar = spektar * maska
    # 5. Pomeramo koordinatni pocetak nazad, pa radimo inverznu FFT.
    rezultat = np.fft.ifft2(np.fft.ifftshift(filtrirani_spektar)).real
    rezultat = np.clip(rezultat, 0, 255).astype(np.uint8)
    return rezultat, amplituda_log, maska, sorted(detektovane)


def prikazi_i_sacuvaj(slika, rezultat, amplituda_log, maska, naziv):
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    ax[0].imshow(slika, cmap='gray', vmin=0, vmax=255)
    ax[0].set_title('Original sa sumom')
    ax[1].imshow(amplituda_log, cmap='gray')
    ax[1].set_title('FFT - log amplituda')
    ax[2].imshow(maska, cmap='gray', vmin=0, vmax=1)
    ax[2].set_title('Maska (crno = uklonjeno)')
    ax[3].imshow(rezultat, cmap='gray', vmin=0, vmax=255)
    ax[3].set_title('Filtrirana slika')
    
    for a in ax:
        a.axis('off')
    fig.tight_layout()
    fig.savefig(IZLAZ / f'{naziv}_prikaz.png', dpi=140)

    plt.show()
    plt.close(fig)


def main():
    for putanja in sorted(ULAZ.glob('slika_*.png')):
        slika = cv2.imread(str(putanja), cv2.IMREAD_GRAYSCALE)
        if slika is None:
            print(f'Ne mogu da ucitam: {putanja}')
            continue
        rezultat, amplituda_log, maska, tacke = ukloni_periodicni_sum(slika)
        cv2.imwrite(str(IZLAZ / f'{putanja.stem}_filtrirana.png'), rezultat)
        prikazi_i_sacuvaj(slika, rezultat, amplituda_log, maska, putanja.stem)
        print(f'{putanja.name}: uklonjeno {len(tacke)} frekventnih pikova: {tacke}')


if __name__ == '__main__':
    main()
