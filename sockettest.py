import time
import socket
import asyncio
import io


COMMON_PORT = 8008
INST_A_IP = '127.0.0.1'

class webWrapper:

    def __init__(self, ip, port, isHost):

        self.__ip = ip
        self.__port = port
        self.__is_host = isHost
        
        self.__rxQueue: io.BytesIO = io.BytesIO()
        self.__txQueue: io.BytesIO = io.BytesIO()

        self.__reader: asyncio.StreamReader|None = None
        self.__writer: asyncio.StreamWriter|None = None

        self.__server = None

        self.__connectionLoopTask: asyncio.Task|None = None

    def __connection_cb(self, reader, writer):
        addr = writer.get_extra_info('peername')
        if addr[0] != self.__ip:
            print(f"Rejecting invalid client from {addr[0]}:{addr[1]}")
            writer.close()
            return
        print(f"Client connected from {addr[0]}:{addr[1]}")
        self.__reader: asyncio.StreamReader = reader
        self.__writer: asyncio.StreamWriter = writer
        self.__server.close()

        if self.__connectionLoopTask is not None:
            self.__connectionLoopTask.cancel()
        self.__connectionLoopTask = asyncio.create_task(self.__connectionLoop())

    async def __connectionLoop(self):
        while True:
            if self.__writer and not self.__writer.is_closing():
                if self.__txQueue.tell() > 0:
                    self.__txQueue.seek(0)
                    data = self.__txQueue.read()
                    self.__writer.write(data)
                    await self.__writer.drain()
                    self.__txQueue = io.BytesIO()
            
            if self.__reader:
                try:
                    data = await asyncio.wait_for(self.__reader.read(4096), timeout=0.05)
                except asyncio.TimeoutError:
                    data = b""

                if data == b"":
                    if self.__writer and self.__writer.is_closing():
                        break
                else:
                    self.__rxQueue.write(data)
            
            await asyncio.sleep(0.001)

    async def aconnect(self):
        print("connecting!")
        if self.__is_host:
            print(f"Host IP: {socket.gethostbyname(socket.gethostname())}")
            self.__server = await asyncio.start_server(self.__connection_cb, socket.gethostbyname(socket.gethostname()), int(self.__port))
            await self.__server.start_serving()
        else:
            self.__reader, self.__writer = await asyncio.open_connection(self.__ip, int(self.__port))
            if self.__connectionLoopTask is not None:
                self.__connectionLoopTask.cancel()
            self.__connectionLoopTask = asyncio.create_task(self.__connectionLoop())

    async def aclose(self):
        if self.__connectionLoopTask is not None:
            self.__connectionLoopTask.cancel()
            try:
                await self.__connectionLoopTask
            except asyncio.CancelledError:
                pass
            self.__connectionLoopTask = None

        if self.__writer is not None:
            try:
                self.__writer.close()
                await self.__writer.wait_closed()
            except Exception:
                pass
            self.__writer = None
            self.__reader = None

        if self.__server is not None:
            try:
                self.__server.close()
                await self.__server.wait_closed()
            except Exception:
                pass
            self.__server = None
    
    def writeData(self, data: bytes):
        txdata = None
        if not isinstance(data, bytes):
            try:
                txdata = bytes(data)
            except:
                raise TypeError("data must be of type bytes or castable to bytes")
        else:
            txdata = data
        self.__txQueue.write(txdata)
    
    def readData(self, nbytes: int) -> bytes:
        self.__rxQueue.seek(0)
        data = self.__rxQueue.read(nbytes)
        remaining = self.__rxQueue.read()
        self.__rxQueue = io.BytesIO()
        self.__rxQueue.write(remaining)
        return data
    
    def __del__(self):
        try:
            if self.__connectionLoopTask is not None:
                self.__connectionLoopTask.cancel()
            if self.__writer is not None:
                self.__writer.close()
            if self.__server is not None:
                self.__server.close()
        except Exception:
            pass

async def main():
    host_ip = socket.gethostbyname(socket.gethostname())
    port = 8888

    serverIf = webWrapper(host_ip, port, True)
    clientIf = webWrapper(host_ip, port, False)

    await serverIf.aconnect()
    await clientIf.aconnect()

    clientIf.writeData(b"client -> server")
    serverIf.writeData(b"server -> client")

    try:
        while True:
            data = serverIf.readData(64)
            if len(data) > 0:
                print("server got:", data)

            data = clientIf.readData(64)
            if len(data) > 0:
                print("client got:", data)

            # IMPORTANT: yield control so background tasks can run.
            await asyncio.sleep(0.01)
    finally:
        await clientIf.aclose()
        await serverIf.aclose()

if __name__ == '__main__':

    asyncio.run(main())