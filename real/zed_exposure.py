"""Exposure and gain of the ZED 2i's two image sensors over its UVC extension unit, while another program streams.
Register protocol from Stereolabs' zed-open-capture (MIT, dde69ee, src/videocapture.cpp). Touches only the auto exposure
bit and the sensors' exposure and gain registers. Raw exposure: up to 1550 at 15 fps, 1100 at 30 fps (whole frame time)."""
import ctypes,fcntl,os,time
QUERY=0xC0107521; SET_CUR,GET_CUR,GET_LEN=0x01,0x81,0x85
class _Q(ctypes.Structure): _fields_=[('unit',ctypes.c_uint8),('selector',ctypes.c_uint8),('query',ctypes.c_uint8),('size',ctypes.c_uint16),('data',ctypes.c_void_p)]
ISP=(0x80181033,0x80181833); EXP=(0x3500,0x3501,0x3502); GAIN=(0x3507,0x3508,0x3509); CHIP=(0x300A,0x300B)
class Sensors:
    def __init__(self,dev='/dev/v4l/by-id/usb-Technologies__Inc._ZED_2i_OV0001-video-index0'): self.fd=os.open(dev,os.O_RDWR|os.O_NONBLOCK)
    def close(self): os.close(self.fd)
    def _io(self,query,buf): fcntl.ioctl(self.fd,QUERY,_Q(4,2,query,len(buf),ctypes.addressof(buf)))
    def _cmd(self,b,read):
        n=(ctypes.c_uint8*2)(); self._io(GET_LEN,n); buf=(ctypes.c_uint8*(n[0]+256*n[1]))(*b[:n[0]+256*n[1]]); self._io(SET_CUR,buf); time.sleep(.002)
        if read: self._io(GET_CUR,buf); return buf[17]
    def _sys(self,a,v=None):
        b=bytearray(384); b[0]=0x51 if v is None else 0x50; b[1]=0xA2; b[3]=4; b[4]=1; b[5:9]=a.to_bytes(4,'big'); b[10]=1; b[12]=1; b[16]=v or 0; return self._cmd(b,v is None)
    def _sen(self,side,a,v=None):
        b=bytearray(384); b[0]=0x51 if v is None else 0x50; b[1]=0xA5 if side else 0xA3; b[2]=0x6C; b[3]=2; b[4]=1; b[5:9]=a.to_bytes(4,'big'); b[9]=0x90; b[10]=1; b[12]=1; b[16]=v or 0; return self._cmd(b,v is None)
    def _alive(self,s): return (self._sen(s,CHIP[0])<<8|self._sen(s,CHIP[1]))==0x4688
    def _regs(self,s,addr,val=None):
        """Read, or write and read back; repeated until the sensor answers properly (it can be silent for seconds)."""
        end=time.monotonic()+6
        while time.monotonic()<end:
            if self._alive(s):
                out=[]
                for i,a in enumerate(addr):
                    if val is not None: self._sen(s,a,val[i])
                    x,y=self._sen(s,a),self._sen(s,a); out.append(x if x==y and (val is None or x==val[i]) else None)
                if None not in out and self._alive(s): return out
            time.sleep(.01)
        raise OSError(f'image sensor {s} does not answer')
    def auto(self,on=None):
        if on is not None:
            for a in ISP: v=self._sys(a); self._sys(a,v|2 if on else v&0xFD)
            if not on: time.sleep(.4)
        return [bool(self._sys(a)&2) for a in ISP]
    def get(self):
        r=[]
        for s in (0,1): e,g=self._regs(s,EXP),self._regs(s,GAIN); r.append((e[0]<<12|e[1]<<4|e[2]>>4,g[1]<<8|g[2]))
        return r   # [(exposure, gain)] left, right
    def set(self,exposure,gain):
        assert 2<=exposure<=1550 and 0<=gain<=255   # gain: the first, continuous zone only
        if any(self.auto()): self.auto(False)
        for s in (0,1): self._regs(s,EXP,[exposure>>12&255,exposure>>4&255,exposure<<4&0xF0]); self._regs(s,GAIN,[0,gain>>8,gain&255])
        return self.get()
