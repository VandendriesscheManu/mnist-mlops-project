from PIL import Image, ImageOps

def preprocess_mnist(img: Image.Image) -> Image.Image:
    # 1) grayscale
    img = img.convert("L")

    # 2) invert (MNIST: wit cijfer op zwarte achtergrond)
    img = ImageOps.invert(img)

    # 3) simple threshold (helpt bij tekeningen / foto’s)
    img = img.point(lambda x: 255 if x > 80 else 0)

    # 4) crop naar bounding box (als er effectief pixels zijn)
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    # 5) resize naar 20x20 (MNIST-achtig)
    img = img.resize((20, 20), Image.LANCZOS)

    # 6) center in 28x28 canvas
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(img, ((28 - 20) // 2, (28 - 20) // 2))

    return canvas
