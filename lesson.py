"""Read one recorded LIBERO episode. No motors, downloads or training."""
from pathlib import Path
import cv2
import numpy as np
from train import episode, H

def main():
    x,s,a=episode(Path("data/405.parquet"))
    print("windows, height, width, RGB x 2:",x.shape)
    print("state:",s.shape,"actions:",a.shape)
    print("state at frame 0:",s[0].round(3))
    print("first action:",a[0,0].round(3))
    for k in (2,5,10):
        np.testing.assert_array_equal(a[0,k:],a[k,:H-k])
        print(f"execute {k}, reobserve at frame {k}, overlap {H-k} actions")
    frames=[]
    for i in (0,len(x)//2,len(x)-1):
        frames.append(np.hstack([x[i,:,:,:3],x[i,:,:,3:]]))
    path=Path("runs/lesson.jpg")
    path.parent.mkdir(exist_ok=True)
    assert cv2.imwrite(str(path),cv2.resize(np.vstack(frames)[:,:,::-1],(512,768)))
    print(path)

if __name__=="__main__":
    main()
