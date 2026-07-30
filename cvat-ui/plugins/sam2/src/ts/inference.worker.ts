// Copyright (C) 2024 CVAT.ai Corporation
//
// SPDX-License-Identifier: MIT

import { InferenceSession, env, Tensor } from 'onnxruntime-web';

let decoder: InferenceSession | null = null;

env.wasm.wasmPaths = '/assets/';
// LAN deployments commonly use an IP address over HTTP, where SharedArrayBuffer
// and multithreaded WASM are unavailable because the origin is not trustworthy.
env.wasm.numThreads = 1;

export enum WorkerAction {
    INIT = 'init',
    DECODE = 'decode',
}

export interface InitBody {
    decoderURL: string;
}

export interface DecodeBody {
    imageEmbed: Float32Array;
    highResFeats0: Float32Array;
    highResFeats1: Float32Array;
    pointCoords: Float32Array;
    pointLabels: Float32Array;
    width: number;
    height: number;
    maskInput: Float32Array | null;
}

export interface WorkerOutput {
    action: WorkerAction;
    error?: string;
}

export interface WorkerInput {
    action: WorkerAction;
    payload: InitBody | DecodeBody;
}

const errorToMessage = (error: unknown): string => {
    if (error instanceof Error) {
        return error.message;
    }
    if (typeof error === 'string') {
        return error;
    }

    console.error(error);
    return 'Unknown error, please check console';
};

// eslint-disable-next-line no-restricted-globals
if ((self as any).importScripts) {
    onmessage = (e: MessageEvent<WorkerInput>) => {
        if (e.data.action === WorkerAction.INIT) {
            if (decoder) {
                return;
            }

            const body = e.data.payload as InitBody;
            InferenceSession.create(body.decoderURL).then((decoderSession: InferenceSession) => {
                decoder = decoderSession;
                postMessage({ action: WorkerAction.INIT });
            }).catch((error: unknown) => {
                postMessage({ action: WorkerAction.INIT, error: errorToMessage(error) });
            });
        } else if (!decoder) {
            postMessage({
                action: e.data.action,
                error: 'Worker was not initialized',
            });
        } else if (e.data.action === WorkerAction.DECODE) {
            const body = e.data.payload as DecodeBody;
            const feeds: Record<string, Tensor> = {
                image_embed: new Tensor('float32', body.imageEmbed, [1, 256, 64, 64]),
                high_res_feats_0: new Tensor('float32', body.highResFeats0, [1, 32, 256, 256]),
                high_res_feats_1: new Tensor('float32', body.highResFeats1, [1, 64, 128, 128]),
                point_coords: new Tensor(
                    'float32',
                    body.pointCoords,
                    [1, body.pointCoords.length / 2, 2],
                ),
                point_labels: new Tensor('float32', body.pointLabels, [1, body.pointLabels.length]),
                orig_im_size: new Tensor('int32', [body.height, body.width]),
                mask_input: new Tensor(
                    'float32',
                    body.maskInput ?? new Float32Array(256 * 256),
                    [1, 1, 256, 256],
                ),
                has_mask_input: new Tensor('float32', [body.maskInput ? 1 : 0]),
            };

            decoder.run(feeds).then((results: Record<string, Tensor>) => {
                postMessage({
                    action: WorkerAction.DECODE,
                    payload: {
                        masks: {
                            data: results.masks.data,
                            dims: results.masks.dims,
                        },
                        lowResMasks: results.low_res_masks.data,
                        xtl: Number(results.xtl.data[0]),
                        ytl: Number(results.ytl.data[0]),
                        xbr: Number(results.xbr.data[0]),
                        ybr: Number(results.ybr.data[0]),
                    },
                });
            }).catch((error: unknown) => {
                postMessage({ action: WorkerAction.DECODE, error: errorToMessage(error) });
            });
        }
    };
}