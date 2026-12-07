# Origami Studio 核心求解器代码

这是从 Origami Studio 项目筛选出的求解器与几何核心代码副本，不包含界面、桌面应用外壳、构建产物、依赖缓存或用户数据。原项目没有被修改。

## 目录

- `src/origami/`：折叠运动学、约束与闭合、刚体装配、点接触拟合、碰撞检查及几何支持代码。
- `src/kinematics/`：闭合角与立体角求解。
- `src/parametric/`：参数化单元生成、多单元装配与拓扑编排。
- `src/topology/`：半边网格与拓扑数据结构。
- `*.test.ts`：对应核心模块的回归测试。

## 本地验证

需要 Node.js 和 npm：

```sh
npm install
npm test
npm run typecheck
```

运行依赖为 `three`；测试与类型检查使用 `vitest`、`typescript` 和对应类型包。代码目录保留原有相对导入结构。

## 发布前确认

此目录是源码筛选副本，不含许可证文件。公开上传前，请确认源码与所含第三方组件的授权，并按项目实际授权补齐许可证和署名信息。
