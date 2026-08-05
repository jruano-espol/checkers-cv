import ctypes
import time

import cv2
import sdl3

import hand_detector
from utils import *
from board_finder import BoardFinder
from piece_solver import PieceSolver
from square_solver import SquareSolver

IP_ADDRESS = "192.168.100.12:8080"

WINDOW_TITLE = b"Checkers"
LOGICAL_WINDOW_W = 640*2
LOGICAL_WINDOW_H = 480
URL = f"http://{IP_ADDRESS}/video"
RECONNECT_INTERVAL_SECONDS = 2.0


def main():
    if not sdl3.SDL_Init(sdl3.SDL_INIT_VIDEO):
        print("ERROR: Failed to initialize SDL3.")
        exit(1)

    window = sdl3.SDL_CreateWindow(WINDOW_TITLE, LOGICAL_WINDOW_W, LOGICAL_WINDOW_H, sdl3.SDL_WINDOW_RESIZABLE)
    renderer = sdl3.SDL_CreateRenderer(window, None)
    sdl3.SDL_SetRenderLogicalPresentation(renderer, LOGICAL_WINDOW_W, LOGICAL_WINDOW_H, sdl3.SDL_LOGICAL_PRESENTATION_LETTERBOX)

    first_frame_width: int = 0
    first_frame_height: int = 0
    video_capture: cv2.VideoCapture|None = None
    video_texture: sdl3.LP_SDL_Texture|None = None

    connector = AsyncVideoCaptureConnector()
    board_finder = BoardFinder()
    square_solver = SquareSolver()
    piece_solver = PieceSolver()

    should_close_app = False
    event = sdl3.SDL_Event()

    while not should_close_app:
        # Polling events from the event queue.
        while sdl3.SDL_PollEvent(ctypes.byref(event)):
            if event.type == sdl3.SDL_EVENT_QUIT:
                should_close_app = True
                break
        if should_close_app:
            break

        if video_capture == None:
            connector.start_connect(URL)

        connection_result = connector.get_connection_result()
        if connection_result != None:
            video_capture, first_frame = connection_result
            first_frame_height, first_frame_width = first_frame.shape[:2]
            if video_texture != None:
                sdl3.SDL_DestroyTexture(video_texture)
            video_texture = texture_from_image(renderer, first_frame)

        if video_capture != None:
            ret, frame = video_capture.read()
            if not ret:
                video_capture.release()
                video_capture = None
            else:
                frame_height, frame_width = frame.shape[:2]
                assert video_texture != None
                assert frame_width == first_frame_width
                assert frame_height == first_frame_height
                update_texture_with_image(video_texture, frame)
                board_finder.update(frame)
                square_solver.update(board_finder, hand_detector.is_hand_on_image(frame))
                piece_solver.update(square_solver)

        sdl3.SDL_SetRenderDrawColorFloat(renderer, 0.0, 0.0, 0.0, 1.0)
        sdl3.SDL_RenderClear(renderer)

        if video_texture != None:
            video_destination_rect = sdl3.SDL_FRect(0, 0, LOGICAL_WINDOW_W/2, LOGICAL_WINDOW_H)
            sdl3.SDL_RenderTexture(renderer, video_texture, None, video_destination_rect)

        if video_capture == None:
            scale = 2
            text = b"Trying to connect..." if connector.connecting else b"Disconnected"
            box_rect = sdl3.SDL_FRect(0, 0, len(text) * 8 * scale, 8 * scale)
            box_rect.x = (LOGICAL_WINDOW_W/2 - box_rect.w)/2
            box_rect.y = (LOGICAL_WINDOW_H   - box_rect.h)/2
            sdl3.SDL_SetRenderDrawColorFloat(renderer, 0.2, 0.2, 0.2, 1.0)
            sdl3.SDL_RenderFillRect(renderer, box_rect)

            sdl3.SDL_SetRenderDrawColorFloat(renderer, 1.0, 1.0, 1.0, 1.0)
            sdl3.SDL_SetRenderScale(renderer, scale, scale)
            sdl3.SDL_RenderDebugText(renderer, box_rect.x / scale, box_rect.y / scale, text)
            sdl3.SDL_SetRenderScale(renderer, 1.0, 1.0)

        # The middle line that separates both halves.
        sdl3.SDL_SetRenderDrawColorFloat(renderer, 0.2, 0.2, 0.2, 1.0)
        sdl3.SDL_RenderLine(renderer, LOGICAL_WINDOW_W/2, 0, LOGICAL_WINDOW_W/2, LOGICAL_WINDOW_H)

        draw_grid(renderer, LOGICAL_WINDOW_W, LOGICAL_WINDOW_H, piece_solver)

        # A line rect that makes it easier to see the boundaries of the screen on a resolution different to the original.
        screen_rect = sdl3.SDL_FRect(0, 0, LOGICAL_WINDOW_W, LOGICAL_WINDOW_H)
        sdl3.SDL_SetRenderDrawColorFloat(renderer, 0.2, 0.2, 0.2, 1.0)
        sdl3.SDL_RenderRect(renderer, screen_rect)

        sdl3.SDL_RenderPresent(renderer)

    hand_detector.close()

    if video_capture != None:
        video_capture.release()

    if video_texture != None:
        sdl3.SDL_DestroyTexture(video_texture)

    sdl3.SDL_DestroyRenderer(renderer)
    sdl3.SDL_DestroyWindow(window)

    sdl3.SDL_Quit()


if __name__ == "__main__":
    main()
