import argparse
import cv2
import numpy as np


def ukloni_sitne_komponente(ivice, min_povrsina=40):
    _, oznake, statistika, _ = cv2.connectedComponentsWithStats(ivice, connectivity=8)

    zadrzi = statistika[:, cv2.CC_STAT_AREA] >= min_povrsina

    zadrzi[0] = False

    return zadrzi[oznake].astype(np.uint8) * 255


def comic_filter(slika):
    siva = cv2.cvtColor(slika, cv2.COLOR_BGR2GRAY)

    ivice = cv2.Canny(cv2.GaussianBlur(siva, (5, 5), 2.0), 20, 70, L2gradient=True)

    kanal_b = cv2.cvtColor(slika, cv2.COLOR_BGR2LAB)[..., 2]

    ivice |= cv2.Canny(cv2.GaussianBlur(kanal_b, (5, 5), 2.0), 20, 50, L2gradient=True)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    ivice = ukloni_sitne_komponente(cv2.morphologyEx(ivice, cv2.MORPH_CLOSE, kernel))

    maska_ivica = cv2.dilate(ivice, kernel) > 0

    ujednaceno = cv2.pyrMeanShiftFiltering(cv2.medianBlur(slika, 9), 22, 18, maxLevel=2)

    hsv = cv2.cvtColor(ujednaceno, cv2.COLOR_BGR2HSV).astype(np.float32)

    hsv[..., 1] *= 1.2

    svetlina = hsv[..., 2] / 255

    hsv[..., 2] = (svetlina + 0.65 * svetlina * (1 - svetlina) * (2 * svetlina - 1)) * 255

    boja = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    boja *= [0.96, 1.0, 1.035]

    osvetljenost = cv2.cvtColor(ujednaceno, cv2.COLOR_BGR2GRAY).astype(np.float32)

    tamnije_od_okoline = np.clip((cv2.GaussianBlur(osvetljenost, (0, 0), 22) - osvetljenost) / 55, 0, 1)

    y, x = np.ogrid[:osvetljenost.shape[0], :osvetljenost.shape[1]]

    u, w = (x + y) / 8.5, (x - y) / 8.5

    rastojanje = np.hypot(u % 1 - 0.5, w % 1 - 0.5)

    poluprecnik = 0.23 + 0.09 * np.clip((235 - osvetljenost) / 235, 0, 1) + 0.12 * tamnije_od_okoline

    tackice = np.clip((poluprecnik - rastojanje) * 12 + 0.5, 0, 1)

    boja *= 1 - (tackice * (0.39 + 0.30 * tamnije_od_okoline))[..., None]

    rezultat = (np.clip(boja, 0, 255).astype(np.uint8) // 32) * 32 + 16

    rezultat[maska_ivica] = 0
    return rezultat


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ulaz', nargs='?', default='ulazna slika.png')
    parser.add_argument('izlaz', nargs='?', default='comic_kratak.png')
    args = parser.parse_args()

    original = cv2.imread(args.ulaz)
    if original is None:
        parser.error('Slika nije ucitana: ' + args.ulaz)

    filtrirana = comic_filter(original)
    cv2.imwrite(args.izlaz, filtrirana)

    for naziv, prikaz in (('Original', original), ('Comic filter', filtrirana)):
        cv2.namedWindow(naziv, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(naziv, 900, int(900 * prikaz.shape[0] / prikaz.shape[1]))
        cv2.imshow(naziv, prikaz)

    cv2.waitKey(0)
    cv2.destroyAllWindows()