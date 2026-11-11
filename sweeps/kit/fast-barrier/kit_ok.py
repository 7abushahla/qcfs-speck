import sys, time, samna
time.sleep(3)
d = samna.device.get_unopened_devices()
if not d: sys.exit(1)
dk = samna.device.open_device(d[0]); time.sleep(0.5); samna.device.close_device(dk)
