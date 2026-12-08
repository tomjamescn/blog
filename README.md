# 知行笔记

基于 [Astro](https://astro.build) + [Fuwarí](https://github.com/saicaca/fuwari) 的个人博客，内容用 [Pages CMS](https://pagescms.org) 网页后台编辑，托管在 Cloudflare Pages。

## 写文章

打开 <https://app.pagescms.org> → 用 GitHub 登录 → 选择本仓库 → 「文章」→ 新建。

保存后 Pages CMS 会提交一次 commit，Cloudflare Pages 自动重新构建。

本地预览（可选）：

```bash
pnpm install
pnpm dev          # http://localhost:4321
pnpm build        # 产物在 dist/
```

## Cloudflare Pages 部署设置

| 项 | 值 |
| --- | --- |
| 构建命令 | `pnpm build` |
| 输出目录 | `dist` |
| 环境变量 | `NODE_VERSION=22` |

## 站点配置

站点名称、副标题、头像、导航、主题色在 `src/config.ts`；后台只管理文章、关于页和图片。

图片上传目录是 `public/images`，正文/封面里写成 `/images/xxx.png`。

## 文章字段

```yaml
---
title: 标题            # 必填
published: 2026-12-08  # 必填
updated: 2026-12-09    # 可选
description: 摘要
image: /images/cover.png  # 封面
tags: [标签1, 标签2]
category: 分类
draft: false           # true 表示草稿，不发布
---
```
