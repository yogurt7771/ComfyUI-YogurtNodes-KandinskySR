from .yogurt_kandinsky_sr.nodes import KandinskySRExtension


async def comfy_entrypoint():
    return KandinskySRExtension()
