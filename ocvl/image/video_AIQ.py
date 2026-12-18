import os
import numpy as np
import AIQ
import cv2
import warnings
from tkinter import Tk, simpledialog
import pandas as pd

if __name__ == '__main__':
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    root = Tk()
    videos, path = AIQ.get_files()

    # have the user input the name of the file
    filename = simpledialog.askstring(title="SNR Output Filename",
                                      prompt="Input the filename for the SNR values:",
                                      initialvalue="video_SNR_values", parent=root)

    array_length = simpledialog.askstring(title="Max Number of Frames",
                                      prompt="Input the max number of frames possible:",
                                      initialvalue="150", parent=root)

    full_path = os.path.join(path, filename)
    temp = np.empty((int(array_length), len(videos)), dtype=object)

    f_videos = []

    for j in range(0, len(videos)):
        cap = cv2.VideoCapture(videos[j])
        f_num = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        snr_vals = []
        f_videos.append(videos[j].split("/")[-1])

        for f in range(0, f_num):
            # open video and obtain frame in gray scale
            ret, frame = cap.read()
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # calculate the SNR value
            frame_snr = AIQ.aiq(frame)

            # write the SNR value to file
            snr_vals.append(str(frame_snr))

        temp[:(f + 1), j] = np.array(snr_vals)

    results = pd.DataFrame(temp)
    results.columns = np.array(f_videos)
    results.to_csv(full_path + '.csv', index=False)